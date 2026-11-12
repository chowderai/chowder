"""Source-routing unit seam; real provider-process lifetime is tested separately."""


def install_inline_hf_worker(monkeypatch):
    from chowder._cancel import raise_if_cancelled
    from chowder.engine._hf_source_worker import resolve

    def run(module, request, cancel_check, *, label):
        assert module == "chowder.engine._hf_source_worker"
        raise_if_cancelled(cancel_check)
        result = resolve(request, lambda _event: None)
        raise_if_cancelled(cancel_check)
        return result

    monkeypatch.setattr("chowder.engine._backends.run_isolated_worker", run)
