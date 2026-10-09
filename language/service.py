from interfaces import LanguageRequest, LanguageResult


class LanguageService:
    def __init__(self, provider) -> None:
        if not callable(getattr(provider, "interpret", None)):
            raise TypeError("Language provider needs an interpret() method")
        self.provider = provider

    def interpret(
        self,
        request: LanguageRequest | str,
        available_object_labels=(),
    ) -> LanguageResult:
        if isinstance(request, str):
            request = LanguageRequest(request, tuple(available_object_labels))

        result = self.provider.interpret(request)
        if not isinstance(result, LanguageResult):
            raise TypeError("Language provider returned an invalid result")
        return result

