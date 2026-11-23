"""Built-in city/country data adapters (auto-registered on import)."""

from crime_forecaster.data.adapters.acled import AcledAdapter
from crime_forecaster.data.adapters.socrata import SocrataAdapter
from crime_forecaster.data.adapters.toronto import TorontoAdapter
from crime_forecaster.data.adapters.uk_police import UkPoliceAdapter

__all__ = ["AcledAdapter", "SocrataAdapter", "TorontoAdapter", "UkPoliceAdapter"]
