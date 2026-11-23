"""Domain-specific exceptions shared across all pipeline stages."""


class CrimeForecasterError(Exception):
    """Base exception for the Crime Hotspot Forecaster system."""


class CityNotFoundError(CrimeForecasterError):
    """Raised when a requested city has no registered configuration."""


class AdapterNotFoundError(CrimeForecasterError):
    """Raised when a city config references an unregistered data adapter."""


class SchemaDriftError(CrimeForecasterError):
    """Raised when an external data source breaks expected schema contracts.

    Example: LAPD switching from UCR to NIBRS on 7 Mar 2024.
    Must fail loudly in CI/ingestion before bad data reaches training.
    """


class DataLeakageError(CrimeForecasterError):
    """Raised when a temporal split or feature computation violates causal ordering."""


class ModelNotFoundError(CrimeForecasterError):
    """Raised when no trained model artifact is available for the requested city."""
