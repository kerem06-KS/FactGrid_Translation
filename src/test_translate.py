import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

def translate(sentences, model_name):
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    batch = tok(sentences, return_tensors="pt", padding=True)
    out = model.generate(**batch)
    return tok.batch_decode(out, skip_special_tokens=True)

turkish = [
    "Merhaba dünya, bugün hava çok güzel.",
    "Tablet Kayseri yakınlarındaki bir kazıda bulundu.",
    "Tüccar gümüşü şehre getirdi.",
    "Bu belge on iki yıl önce yazılmıştır.",
    "Kütüphane sabah dokuzda açılır.",
]
english = [
    "Hello world, the weather is very nice today.",
    "The tablet was found at an excavation near Kayseri.",
    "The merchant brought the silver to the city.",
    "This document was written twelve years ago.",
    "The library opens at nine in the morning.",
]

tr_to_en = translate(turkish, "Helsinki-NLP/opus-mt-tr-en")
en_to_tr = translate(english, "Helsinki-NLP/opus-mt-tc-big-en-tr")

df = pd.DataFrame({
    "turkish_original": turkish, "tr_to_en": tr_to_en,
    "english_original": english, "en_to_tr": en_to_tr,
})
print(df.to_string())
df.to_csv("results/test_translations.csv", index=False)
