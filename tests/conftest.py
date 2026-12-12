import pytest


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Nessun download reale da Hugging Face nei test (i singoli test possono
    sostituire snapshot_download con un falso)."""
    import huggingface_hub

    def offline(*a, **kw):
        raise OSError("rete disabilitata nei test")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", offline)
