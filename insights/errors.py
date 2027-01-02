"""Describe exceptions for logs, stored run records and job output, with credentials removed.

The shared runtime cleans only the lines it writes itself. An exception that reaches this service
keeps its original text, which can quote a connection string, so everything here that writes
one goes through these two functions.
"""

from common import describe_exception as _describe_exception
from common.redaction import redact_secrets, redacted_traceback


__all__ = ["describe_exception", "redact_secrets", "redacted_traceback"]


def describe_exception(exc: BaseException) -> str:
    """``TypeName: message`` (or just the type name when there is no message), with credentials removed."""
    return redact_secrets(_describe_exception(exc))
