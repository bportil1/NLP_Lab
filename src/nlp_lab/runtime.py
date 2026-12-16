"""Explicit execution boundaries; PAH_Shared owns external-policy interpretation.

No provider discovery/import, package installation, hardware probe or network I/O.
The guards are checks for cooperative callers, not an operating-system sandbox.
"""
from __future__ import annotations

from importlib import metadata
import re
import sys

from .contracts import ProviderDescriptor

SHARED_REQUIREMENT = 'pah-shared>=0.4.2,<0.5'
SHARED_POLICY_APIS = ('runtime_policy_snapshot', 'external_decision', 'require_external')


class RuntimeRestrictionError(PermissionError):
    """An operation cannot proceed through the NLP runtime boundary."""


def _shared():
    try:
        import pah_shared
    except (ImportError, AttributeError):
        return None
    return pah_shared


def _policy_provider():
    shared = _shared()
    if (shared is None or getattr(shared, 'RUNTIME_POLICY_CONTRACT_VERSION', None) != 1
            or not all(callable(getattr(shared, name, None)) for name in SHARED_POLICY_APIS)):
        raise RuntimeRestrictionError('Compatible PAH_Shared runtime policy unavailable; external communication denied.')
    return shared


def policy_status(*, standalone_allow_external: bool = False) -> dict:
    """Observe current policy, never grant execution authority or cache a decision."""
    if type(standalone_allow_external) is not bool:
        raise TypeError('standalone_allow_external must be a boolean')
    try:
        shared = _policy_provider()
    except RuntimeRestrictionError as exc:
        return {'available': False, 'base_external_permitted': False,
                'execution_authorized': False, 'blockers': [str(exc)]}
    return {'available': True, **shared.runtime_policy_snapshot(
        standalone_allow_external=standalone_allow_external)}


def require_local_provider(provider: ProviderDescriptor, capability: str) -> None:
    """Reject external providers on native local-only execution paths.

    Descriptors are declarations, not proof that third-party code is offline.
    Future adapters must validate local artifacts and disable implicit downloads.
    """
    if not isinstance(provider, ProviderDescriptor):
        raise TypeError('Provider descriptor required')
    provider.require_capability(capability)
    if provider.execution != 'local':
        raise RuntimeRestrictionError('External provider cannot execute on the local-only path.')


def require_external_provider(provider: ProviderDescriptor, capability: str, *,
                              standalone_allow_external: bool = False) -> dict:
    """Guard an explicitly requested external provider request immediately before I/O.

    Calling this does not perform I/O or install a provider. A later adapter must
    repeat the check before every external transfer, including retries/redirects.
    """
    if not isinstance(provider, ProviderDescriptor):
        raise TypeError('Provider descriptor required')
    provider.require_capability(capability)
    if provider.execution != 'external':
        raise RuntimeRestrictionError('Local provider must not use external inference.')
    return _policy_provider().require_external(
        'application_service', standalone_allow_external=standalone_allow_external)


def require_external_acquisition(*, standalone_allow_external: bool = False) -> dict:
    """Separate guard for an explicitly requested model/dependency download.

    No downloader is implemented. Local inference permission is not acquisition
    permission; this entry point must be invoked separately for each transfer.
    """
    return _policy_provider().require_external(
        'dependency_download', standalone_allow_external=standalone_allow_external)


def shared_ui_compatible(version: object) -> bool:
    """Conservatively accept stable 0.4.x source releases from 0.4.2 onward.

    Nonstandard/pre-release versions require an explicit compatibility review.
    Actual assets and APIs must also be checked; version alone is insufficient.
    """
    match = re.fullmatch(r'0\.4\.(0|[1-9][0-9]*)', version) if isinstance(version, str) else None
    return match is not None and int(match.group(1)) >= 2


def _installed_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def dependency_report() -> dict:
    """Explicit local diagnostic, not a resolver or installation command.

    Source locations are intended for the terminal, not the browser API.
    """
    import nlp_lab
    from .web import shared_readiness
    shared = _shared()
    loaded_version = getattr(shared, '__version__', None)
    installed = _installed_version('pah-shared')
    nlp_installed = _installed_version('nlp-lab')
    return {
        'python': {'version': sys.version.split()[0], 'executable': sys.executable},
        'nlp_lab': {'loaded_version': nlp_lab.__version__,
                    'distribution_version': nlp_installed,
                    'version_mismatch': nlp_installed is not None and nlp_installed != nlp_lab.__version__,
                    'source': nlp_lab.__file__},
        'pah_shared': {'requirement': SHARED_REQUIREMENT,
                       'loaded_version': loaded_version, 'distribution_version': installed,
                       'source': getattr(shared, '__file__', None),
                       'version_mismatch': installed is not None and loaded_version != installed,
                       'ui': shared_readiness()},
        'policy': policy_status(), 'analysis_ready': False,
        'automatic_installation': False,
    }
