"""LangChain's own conformance suite, run against all six tools.

These are not our tests — they are `langchain-tests`, the suite LangChain
publishes so an integration can be checked against langchain-core's interfaces
by anyone, not just by its author. Every tool here runs both the unit and the
integration suite.

The integration suite invokes the tools for real. That is deliberate: it hits
the open browse route, which needs no API key, so this passes in CI with no
secret configured.
"""
from typing import Type

from langchain_core.tools import BaseTool
from langchain_tests.unit_tests import ToolsUnitTests
from langchain_tests.integration_tests import ToolsIntegrationTests

from langchain_greencalculus import (
    EmissionFactorLookup,
    EmissionFactorSearch,
    EmissionsCalculator,
    ShipCIICalculator,
    ShipEUETSCalculator,
    ShipFuelEUCalculator,
)

UK_GRID = "grid.gbr.electricity.location_based"


class _Lookup:
    @property
    def tool_constructor(self) -> Type[BaseTool]:
        return EmissionFactorLookup

    @property
    def tool_constructor_params(self) -> dict:
        return {}

    @property
    def tool_invoke_params_example(self) -> dict:
        return {"key": UK_GRID}


class TestLookupUnit(_Lookup, ToolsUnitTests): ...
class TestLookupIntegration(_Lookup, ToolsIntegrationTests): ...


class _Search:
    @property
    def tool_constructor(self) -> Type[BaseTool]:
        return EmissionFactorSearch

    @property
    def tool_constructor_params(self) -> dict:
        return {}

    @property
    def tool_invoke_params_example(self) -> dict:
        return {"query": "UK grid electricity", "limit": 3}


class TestSearchUnit(_Search, ToolsUnitTests): ...
class TestSearchIntegration(_Search, ToolsIntegrationTests): ...


class _Calc:
    @property
    def tool_constructor(self) -> Type[BaseTool]:
        return EmissionsCalculator

    @property
    def tool_constructor_params(self) -> dict:
        return {}

    @property
    def tool_invoke_params_example(self) -> dict:
        # No API key in CI, so this exercises the documented keyless path: the
        # multiplication is done locally and the tool SAYS it carries no
        # server-side audit trail rather than implying it does.
        return {"key": UK_GRID, "quantity": 1000}


class TestCalcUnit(_Calc, ToolsUnitTests): ...
class TestCalcIntegration(_Calc, ToolsIntegrationTests): ...


class _CII:
    @property
    def tool_constructor(self) -> Type[BaseTool]:
        return ShipCIICalculator

    @property
    def tool_constructor_params(self) -> dict:
        return {}

    @property
    def tool_invoke_params_example(self) -> dict:
        # The ClassNK worked example. With no key in CI this exercises the
        # documented refusal; with one it rates the ship D for 2026.
        return {"ship_type": "bulk", "capacity": 62000, "distance_nm": 60045, "year": 2026,
                "fuel": [{"fuel": "hfo", "tonnes": 5602.76}]}


class TestCIIUnit(_CII, ToolsUnitTests): ...
class TestCIIIntegration(_CII, ToolsIntegrationTests): ...


class _ETS:
    @property
    def tool_constructor(self) -> Type[BaseTool]:
        return ShipEUETSCalculator

    @property
    def tool_constructor_params(self) -> dict:
        return {}

    @property
    def tool_invoke_params_example(self) -> dict:
        # Example 1 of the Commission's Guidance Document No. 1: 200 t MDO, 651.02 t CO2e for 2026.
        return {"year": 2026, "fuel": [{"fuel": "mdo_mgo", "tonnes": 200, "voyage": "intra_eea"}]}


class TestETSUnit(_ETS, ToolsUnitTests): ...
class TestETSIntegration(_ETS, ToolsIntegrationTests): ...


class _FEU:
    @property
    def tool_constructor(self) -> Type[BaseTool]:
        return ShipFuelEUCalculator

    @property
    def tool_constructor_params(self) -> dict:
        return {}

    @property
    def tool_invoke_params_example(self) -> dict:
        # Example 1 of the Commission's FuelEU guidance (June 2026): 12,000 t HFO + 1,400 t MDO, intensity 91.63722.
        return {"year": 2025, "fuel": [{"fuel": "hfo", "tonnes": 12000, "voyage": "intra_eu"},
                                       {"fuel": "mdo_mgo", "tonnes": 1400, "voyage": "intra_eu"}]}


class TestFEUUnit(_FEU, ToolsUnitTests): ...
class TestFEUIntegration(_FEU, ToolsIntegrationTests): ...
