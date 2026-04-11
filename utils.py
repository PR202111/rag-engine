import fitz
from tqdm.auto import tqdm
import re


def text_formatter(text: str)->str:
    text = re.sub(r'[\x00-\x1F\x7F-\x9F]', ' ', text)
    text = text.replace("\n"," ").strip()
    text = re.sub(r'\s+', ' ', text)

    return text.strip()




def open_read_pdf(pdf_path: str)->list[dict]:
  doc = fitz.open(pdf_path)
  pages_and_texts = []

  for page_number,page in tqdm(enumerate(doc)):
    text = page.get_text()
    text = text_formatter(text)
    pages_and_texts.append({
        "page_number":page_number+1,
        "page_char_count": len(text),
        "page_word_count": len(text.split(" ")),
        "page_sentence_count": len(text.split(".")),
        "page_token_count": len(text)/4,
        "text":text
    })

  return pages_and_texts


