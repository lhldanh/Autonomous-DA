import pytest

from dataworker.connectors import Connector
from tests.connectors.contract import ConnectorContract
from tests.connectors.fake import FakeConnector


class TestFakeConnectorContract(ConnectorContract):
    @pytest.fixture
    def connector(self) -> Connector:
        return FakeConnector()
