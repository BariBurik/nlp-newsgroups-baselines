import re
def tokenize(text):
    text = text.lower()
    return re.findall(r"\w+", text)


class TextVectorizer:
    def __init__(self, max_len=1024, word_to_id=None, id_to_word=None):
        if word_to_id:
            self.word_to_id = word_to_id
        else:
            self.word_to_id = {
                "<PAD>": 0,
                "<UNK>": 1,
            }
        if id_to_word:
            self.id_to_word = id_to_word
        else:
            self.id_to_word = ["<PAD>", "<UNK>"]
        self.next_id = 2
        self.transform_arr = []
        self.max_len = max_len


    def fit(self, texts):
        for text in texts:
            tokens = tokenize(text)
            for token in tokens:
                if not (token in self.word_to_id):
                    self.word_to_id[token] = self.next_id
                    self.id_to_word.append(token)
                    self.next_id += 1


    def transform(self, texts):
        self.transform_arr = []
        for text in texts:
            text_ids = []
            tokens = tokenize(text)
            for token in tokens:
                if token in self.word_to_id:
                    text_ids.append(self.word_to_id[token])
                else:
                    text_ids.append(self.word_to_id["<UNK>"])
                if len(text_ids) >= self.max_len:
                    break
            self.transform_arr.append(text_ids)

        return self.transform_arr


    def fit_transform(self, texts):
        self.fit(texts)
        return self.transform(texts)