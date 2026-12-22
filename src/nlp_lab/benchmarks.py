"""NLP-09K: explicitly requested, isolated local CPU and memory benchmarks."""
from dataclasses import asdict, dataclass, fields
import multiprocessing
from statistics import median, stdev
from time import monotonic

from .contracts import ContractError, _id, _json, _json_digest
from .experiments import runtime_snapshot
from .normalization import NormalizationConfig, normalize_corpus
from .tokenization import TokenizationConfig, tokenize_corpus
from .count_vectorization import CountVectorizerConfig, fit_transform_count_corpus
from .tfidf import TfidfConfig, fit_transform_tfidf
from .modeling_workbench import validate_modeling_configuration, run_modeling_workbench


@dataclass(frozen=True)
class BenchmarkOptions:
    warmups: int = 1
    repetitions: int = 3
    timeout_seconds: float = 120
    threads: int | None = 1
    trace_python: bool = False

    def __post_init__(self):
        if (type(self.warmups) is not int or self.warmups < 0
                or type(self.repetitions) is not int or self.repetitions < 1
                or type(self.timeout_seconds) not in (int, float)
                or not 0 < self.timeout_seconds < float('inf')
                or (self.threads is not None and (type(self.threads) is not int or self.threads < 1))
                or type(self.trace_python) is not bool):
            raise ContractError('Invalid benchmark options')


def parse_benchmark_options(value):
    if not isinstance(value, dict) or set(value) - {f.name for f in fields(BenchmarkOptions)}:
        raise ContractError('Invalid benchmark options')
    return BenchmarkOptions(**value)


_TASKS = {'normalize':NormalizationConfig, 'tokenize':TokenizationConfig,
          'count':CountVectorizerConfig, 'tfidf':TfidfConfig}


def _validate_cases(corpus, cases):
    if not isinstance(cases, list) or not cases:
        raise ContractError('Provide benchmark cases')
    names = set()
    for case in cases:
        if (not isinstance(case, dict) or set(case) != {'name', 'task', 'config'}
                or type(case['task']) is not str or not isinstance(case['config'], dict)):
            raise ContractError('Each benchmark case requires name, task and config')
        _id(case['name'], 'benchmark name')
        if case['name'] in names:
            raise ContractError('Duplicate benchmark name')
        names.add(case['name'])
        task, config = case['task'], case['config']
        if task == 'classification':
            _, options, _, predictors, _, _, spec, _, _ = validate_modeling_configuration(corpus, None, config)
            if predictors is not None or spec.mode != 'single' or options.n_jobs != 1:
                raise ContractError('Benchmark classification requires text-only single labels and n_jobs=1')
        elif task in _TASKS:
            cls = _TASKS[task]
            if set(config) - {f.name for f in fields(cls)}:
                raise ContractError(f'Unknown {task} options')
            try:
                cls(**config)
            except (TypeError, ValueError) as exc:
                raise ContractError(f'Invalid {task} configuration: {exc}') from exc
        else:
            raise ContractError('Unsupported benchmark task')


def _execute(corpus, case):
    task, config = case['task'], case['config']
    if task == 'normalize':
        return normalize_corpus(corpus, NormalizationConfig(**config))['result_sha256']
    if task == 'tokenize':
        return tokenize_corpus(corpus, TokenizationConfig(**config))['result_sha256']
    if task == 'count':
        return fit_transform_count_corpus(corpus, CountVectorizerConfig(**config))[1]['result_sha256']
    if task == 'tfidf':
        return fit_transform_tfidf(corpus, TfidfConfig(**config))[1]['result_sha256']
    return run_modeling_workbench(corpus, None, config)['result_sha256']


def _rss_bytes():
    try:
        import resource
        import sys
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes; Linux reports KiB. Other platforms are unspecified.
        if sys.platform == 'darwin':
            return int(value)
        if sys.platform.startswith('linux'):
            return int(value * 1024)
    except (ImportError, OSError, ValueError):
        pass
    return None


def _worker(connection, corpus, case, options):
    try:
        import time
        import tracemalloc
        from contextlib import nullcontext
        if case['task'] == 'classification':
            # Load numerical libraries before applying threadpoolctl limits.
            import ml_lab.classification
            import numpy
        if options.threads is not None and case['task'] == 'classification':
            try:
                from threadpoolctl import threadpool_limits
            except ImportError as exc:
                raise ContractError('Thread limits require local threadpoolctl') from exc
            limits = threadpool_limits(limits=options.threads)
        else:
            limits = nullcontext()
        with limits:
            for _ in range(options.warmups):
                _execute(corpus, case)
            samples = []
            for _ in range(options.repetitions):
                if options.trace_python:
                    tracemalloc.start()
                start_cpu, start = time.process_time(), time.perf_counter()
                digest = _execute(corpus, case)
                wall = time.perf_counter() - start
                cpu = time.process_time() - start_cpu
                peak = tracemalloc.get_traced_memory()[1] if options.trace_python else None
                if options.trace_python:
                    tracemalloc.stop()
                samples.append({'wall_seconds':wall, 'cpu_seconds':cpu,
                                'process_peak_rss_bytes':_rss_bytes(),
                                'python_peak_bytes':peak, 'result_sha256':digest})
        connection.send({'status':'ok', 'samples':samples,
                         'thread_limit_applied':options.threads if case['task'] == 'classification' else None})
    except (BrokenPipeError, EOFError):
        pass  # The parent may have timed out.
    except Exception as exc:
        try:
            connection.send({'status':'error', 'error':type(exc).__name__ + ': ' + str(exc)})
        except (BrokenPipeError, EOFError):
            pass
    finally:
        connection.close()


def _isolated(corpus, case, options):
    context = multiprocessing.get_context('spawn')
    reader, writer = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(writer, corpus, case, options))
    start = monotonic()
    try:
        process.start()
        writer.close()
        remaining = max(0, options.timeout_seconds - (monotonic() - start))
        if reader.poll(remaining):
            try:
                result = reader.recv()
            except EOFError:
                result = {'status':'error', 'error':'Benchmark worker exited without a result'}
        else:
            process.terminate()
            result = {'status':'timeout', 'error':'Worker exceeded the case timeout'}
        return {**result, 'worker_elapsed_seconds':monotonic() - start}
    finally:
        writer.close()
        reader.close()
        if process.pid is not None:
            process.join(timeout=0.2)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()


def _summary(samples, records):
    walls = [s['wall_seconds'] for s in samples]
    cpus = [s['cpu_seconds'] for s in samples]
    rss = [s['process_peak_rss_bytes'] for s in samples if s['process_peak_rss_bytes'] is not None]
    py = [s['python_peak_bytes'] for s in samples if s['python_peak_bytes'] is not None]
    middle = median(walls)
    return {'wall_median_seconds':middle, 'wall_min_seconds':min(walls), 'wall_max_seconds':max(walls),
            'wall_stdev_seconds':stdev(walls) if len(walls) > 1 else None,
            'cpu_median_seconds':median(cpus), 'source_records_per_second':records / middle if middle else None,
            'process_peak_rss_bytes':max(rss) if rss else None,
            'python_peak_bytes':max(py) if py else None,
            'output_stable':len({s['result_sha256'] for s in samples}) == 1}


def run_benchmarks(corpus, cases, options=BenchmarkOptions()):
    """Run explicitly selected cases sequentially in fresh local processes.

    Warmups and measured repetitions share one worker per case. Timeout covers
    startup, warmups and repetitions. No GPU discovery or external I/O is requested.
    """
    if not isinstance(options, BenchmarkOptions):
        raise ContractError('Expected benchmark options')
    _validate_cases(corpus, cases)
    results = []
    for case in cases:
        result = _isolated(corpus, case, options)
        if result['status'] == 'ok':
            result['summary'] = _summary(result['samples'], len(corpus.records))
        results.append({'name':case['name'], **result})
    baseline = results[0].get('summary', {}).get('wall_median_seconds')
    for case, result in zip(cases, results):
        elapsed = result.get('summary', {}).get('wall_median_seconds')
        result['speedup_vs_first'] = (baseline / elapsed if baseline and elapsed
                                       and case['task'] == cases[0]['task'] else None)
    import json
    body = {'schema':'nlp-lab.resource-benchmark@1', 'corpus_sha256':corpus.corpus_sha256,
            'source_records':len(corpus.records), 'cases':json.loads(_json(cases)),
            'options':asdict(options), 'runtime':runtime_snapshot(), 'results':results,
            'scope':{'cpu':'Current worker process CPU time, including its threads.',
                     'memory':'RSS is the worker lifetime high-water mark, including imports and warmups.',
                     'python':'tracemalloc measures Python allocations only and adds overhead when enabled.',
                     'gpu':'No GPU measurement or discovery performed.',
                     'throughput':'Source records per measured execution second; case workloads may differ.'}}
    return {**body, 'result_sha256':_json_digest(body)}


def validate_benchmark_report(report, corpus):
    """Validate report integrity and source binding without rerunning benchmarks."""
    if (not isinstance(report, dict) or report.get('schema') != 'nlp-lab.resource-benchmark@1'
            or report.get('corpus_sha256') != corpus.corpus_sha256
            or report.get('result_sha256') != _json_digest({k:v for k,v in report.items() if k != 'result_sha256'})):
        raise ContractError('Benchmark report checksum or source mismatch')
    return report
