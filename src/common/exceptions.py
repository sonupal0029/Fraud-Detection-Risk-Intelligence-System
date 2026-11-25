"""Custom exceptions so callers can catch precise failure types."""


class FraudPlatformError(Exception):
    """Base class for all project-specific errors."""


class ConfigError(FraudPlatformError):
    """Configuration file is missing or invalid."""


class DataValidationError(FraudPlatformError):
    """Input data does not meet the expected schema or quality rules."""
