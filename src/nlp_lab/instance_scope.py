"""Per-server identity and request scoping. No shared process-global session."""
from dataclasses import dataclass, field
import secrets
from uuid import uuid4

from .contracts import ContractError, _id


def optional_identity(value, name):
    return None if value is None else _id(value, name)


@dataclass(frozen=True)
class InstanceScope:
    instance_id: str
    workspace_id: str
    project_root: str | None
    request_token: str = field(repr=False, compare=False)

    @classmethod
    def create(cls, *, instance_id=None, workspace_id=None, project_root=None):
        instance_id = optional_identity(instance_id, 'instance ID') or 'nlp-' + uuid4().hex
        workspace_id = optional_identity(workspace_id, 'workspace ID') or 'workspace-' + uuid4().hex
        project_root = optional_identity(project_root, 'project root')
        return cls(instance_id, workspace_id, project_root, secrets.token_urlsafe(32))

    def public(self):
        return {'instance_id':self.instance_id, 'workspace_id':self.workspace_id,
                'project_root':self.project_root}

    def accepts(self, token):
        return isinstance(token, str) and token.isascii() and secrets.compare_digest(token, self.request_token)
