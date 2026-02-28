import importlib
import sys
import types


def _install_openai_stub() -> None:
    if "openai" in sys.modules:
        return

    openai_mod = types.ModuleType("openai")

    class _DummyCompletions:
        async def create(self, *args, **kwargs):
            class _Msg:
                content = '{"pipeline": []}'

            class _Choice:
                message = _Msg()

            class _Resp:
                choices = [_Choice()]

            return _Resp()

    class _DummyChat:
        completions = _DummyCompletions()

    class AsyncOpenAI:
        def __init__(self, *args, **kwargs):
            self.chat = _DummyChat()

    class OpenAI(AsyncOpenAI):
        pass

    openai_mod.AsyncOpenAI = AsyncOpenAI
    openai_mod.OpenAI = OpenAI
    sys.modules["openai"] = openai_mod


_install_openai_stub()


def make_module(name: str, **attrs):
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


def import_fresh(module_name: str):
    sys.modules.pop(module_name, None)
    return importlib.import_module(module_name)
