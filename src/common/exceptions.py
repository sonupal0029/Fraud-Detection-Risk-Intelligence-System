"""Custom exceptions so callers can catch precise failure types."""


class FraudPlatformError(Exception):
    """Base class for all project-specific errors."""


class ConfigError(FraudPlatformError):
    """Configuration file is missing or invalid."""


class DataValidationError(FraudPlatformError):
    """Input data does not meet the expected schema or quality rules."""


class DuplicateTransactionError(FraudPlatformError):
    """The same transaction_id was submitted twice."""


class NotFoundError(FraudPlatformError):
    """A requested record does not exist."""
