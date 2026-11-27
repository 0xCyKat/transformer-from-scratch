class Tokenizer:
    def __init__(self):
        self._stoi = {}
        self._itos = {}
        self._special_tokens = ('<|UNK|>', '<|SOS|>', '<|EOS|>', '<|PAD|>')

    def __len__(self):
        return self._stoi.__len__()

    def _tokenize(self, sentence: str):
        return [token for token in sentence.split() if token.strip()]

    def _encode(self, tokens: list[str]) -> list[int]:
        return [self._stoi.get(token, self._stoi.get('<|UNK|>')) for token in tokens]

    def fit(self, sentences: list[str]):
        for i, v in enumerate(self._special_tokens):
            self._stoi[v] = i

        cnt = len(self._special_tokens)

        for sentence in sentences:
            for token in self._tokenize(sentence):
                if self._stoi.get(token) is None:
                    self._stoi[token] = cnt
                    cnt = cnt + 1

        self._itos = {v:k for k,v in self._stoi.items()}


    def transform(self, sentences: list[str]) -> list[list[int]]:
        transformed_sentences = []

        for sentence in sentences:
            tokens = self._tokenize(sentence)
            if tokens:
                transformed_sentences.append(self._encode(tokens))

        return transformed_sentences
