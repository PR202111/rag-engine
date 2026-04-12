from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import nltk
from spacy.lang.en import English
import re
from config import settings
MAX_DEPTH = 5

class Chunking:
    def __init__(self, strategy, pages_and_text):
        self.strategy = strategy.lower()
        print(self.strategy)
        self.pages_and_text = pages_and_text

        # Load NLTK only if needed
        if self.strategy in ["semantic", "recursive","hybrid-semantic"]:
            try:
                nltk.data.find("tokenizers/punkt")
            except LookupError:
                nltk.download("punkt")
                nltk.download("punkt_tab")

        # Load embedding model only for semantic chunking
        if self.strategy in ["semantic","hybrid-semantic"]:
            self.semantic_model = SentenceTransformer(settings.semantic_model)

        # SpaCy sentence splitter
        if self.strategy == "sentence-chunking":
            self.nlp = English()
            self.nlp.add_pipe("sentencizer")
            

    def _apply_overlap(self, chunks, overlap_size=50):

        if overlap_size <= 0 or len(chunks) <= 1:
            return chunks

        overlapped_chunks = []

        for i, chunk in enumerate(chunks):
            if i == 0:
                overlapped_chunks.append(chunk)
                continue

            prev_words = chunks[i - 1].split()
            curr_words = chunk.split()

            overlap = prev_words[-overlap_size:] if len(prev_words) >= overlap_size else prev_words

            overlapped_chunks.append(" ".join(overlap + curr_words))

        return overlapped_chunks

    def _clean_text(self, text: str) -> str:
        # Fix broken words: "b o ok" -> "book"
        text = re.sub(r'\b(?:[a-zA-Z]\s+){2,}[a-zA-Z]\b',
                      lambda m: m.group(0).replace(" ", ""),
                      text)

        # Fix spacing issues
        text = re.sub(r'\s+', ' ', text)

        # Fix punctuation spacing
        text = re.sub(r'\s+([.,!?;:])', r'\1', text)

        return text.strip()

    def _split_list(self, input_list: list, slice_size: int) -> list:
        return [
            input_list[i:i + slice_size]
            for i in range(0, len(input_list), slice_size)
        ]


    def _sentence_wise_chunking(self, text: str, max_num_sentence: int = 10):
        doc = self.nlp(text)
        sentences = [sent.text.strip() for sent in doc.sents]

        sentence_chunks = self._split_list(sentences, max_num_sentence)

        return [" ".join(chunk) for chunk in sentence_chunks]


    def _fixed_chunking(self, text: str, chunk_size: int = 500):
        chunks = []
        current_chunk = ""

        words = text.split()

        for word in words:
            if len(current_chunk) + len(word) + 1 <= chunk_size:
                current_chunk += word + " "
            else:
                chunks.append(current_chunk.strip())
                current_chunk = word + " "

        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks


    def _semantic_chunk_text(
        self,
        text: str,
        similarity_threshold: float = 0.75,
        max_token: int = 500,
    ):
        sentences = nltk.sent_tokenize(text)
        if not sentences:
            return []

        chunks = []
        embeddings = self.semantic_model.encode(sentences)

        current_chunk = [sentences[0]]
        current_embedding = embeddings[0]

        for i in range(1, len(sentences)):
            sim = cosine_similarity(
                [current_embedding], [embeddings[i]]
            )[0][0]

            chunk_token_count = len(" ".join(current_chunk)) // 4

            if sim >= similarity_threshold and chunk_token_count < max_token:
                current_chunk.append(sentences[i])
                current_embedding = embeddings[i]
            else:
                chunks.append(" ".join(current_chunk))
                current_chunk = [sentences[i]]
                current_embedding = embeddings[i]

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks


    def _recursive_chunk_text(
        self,
        text: str,
        max_chunk_size: int = 500,
        min_chunk_size: int = 100,
    ):
        def split_chunk(chunk: str,depth=0):
            if len(chunk) <= max_chunk_size or depth >= MAX_DEPTH:
                return [chunk]

            # Split by paragraphs
            sections = chunk.split("\n\n")
            if len(sections) > 1:
                results = []
                for section in sections:
                    if section.strip():
                        results.extend(split_chunk(section.strip(),depth+1))
                return results

            # Split by lines
            sections = chunk.split("\n")
            if len(sections) > 1:
                results = []
                for section in sections:
                    if section.strip():
                        results.extend(split_chunk(section.strip(),depth+1))
                return results

            # Sentence fallback
            sentences = nltk.sent_tokenize(chunk)

            chunks, current_chunk, current_size = [], [], 0

            for sentence in sentences:
                if current_size + len(sentence) > max_chunk_size:
                    if current_chunk:
                        chunks.append(" ".join(current_chunk))
                    current_chunk = [sentence]
                    current_size = len(sentence)
                else:
                    current_chunk.append(sentence)
                    current_size += len(sentence)

            if current_chunk:
                chunks.append(" ".join(current_chunk))

            return chunks

        raw_chunks = split_chunk(text)

        # Merge small chunks
        final_chunks = []
        for chunk in raw_chunks:
            if len(chunk) < min_chunk_size and final_chunks:
                final_chunks[-1] += " " + chunk
            else:
                final_chunks.append(chunk)

        return final_chunks
    def _hybrid_semantic_chunk_text(
    self,
    text: str,
    similarity_threshold: float = 0.6,
    max_chunk_size: int = 500,
    min_chunk_size: int = 100,
):
    
        semantic_chunks = self._semantic_chunk_text(
            text,
            similarity_threshold=similarity_threshold,
            max_token=max_chunk_size
        )

        final_chunks = []

        for chunk in semantic_chunks:
            if len(chunk) > max_chunk_size:
                refined = self._recursive_chunk_text(
                    chunk,
                    max_chunk_size=max_chunk_size,
                    min_chunk_size=min_chunk_size
                )
                final_chunks.extend(refined)
            else:
                final_chunks.append(chunk)

        return final_chunks

    def chunk(self,overlap_size=0):
        all_chunks = []
        chunk_counter = 0

        for idx, page in enumerate(self.pages_and_text):
            raw_text = page["text"]

            # CLEAN TEXT FIRST
            text = self._clean_text(raw_text)

            if self.strategy == "fixed":
                chunks = self._fixed_chunking(text)

            elif self.strategy == "semantic":
                chunks = self._semantic_chunk_text(text)

            elif self.strategy == "recursive":
                chunks = self._recursive_chunk_text(text)

            elif self.strategy == "sentence-chunking":
                chunks = self._sentence_wise_chunking(text)

            elif self.strategy == "hybrid-semantic":
                chunks = self._hybrid_semantic_chunk_text(text)
                
            else:
                raise ValueError("Invalid strategy")
            if overlap_size:
                chunks = self._apply_overlap(chunks, overlap_size)


            for c_idx, chunk in enumerate(chunks):
                all_chunks.append({
                    "content": chunk,
                    "page": page.get("page_number", idx),
                    "chunk_id":chunk_counter
                })
                chunk_counter += 1

        return all_chunks