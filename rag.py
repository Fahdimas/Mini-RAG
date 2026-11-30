import os
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "openai/gpt-oss-20b"


def baca_pdf(path):
    reader = PdfReader(path)
    teks = ""
    for halaman in reader.pages:
        teks += (halaman.extract_text() or "") + "\n"
    return teks


def potong_teks(teks, ukuran=500, overlap=100):
    teks = " ".join(teks.split())  # rapikan spasi dan enter berlebih
    potongan = []
    mulai = 0
    while mulai < len(teks):
        potongan.append(teks[mulai:mulai + ukuran])
        mulai += ukuran - overlap
    return potongan


def cari_potongan(pertanyaan, potongan, top_k=3):
    vec = TfidfVectorizer()
    matriks = vec.fit_transform(potongan)
    q = vec.transform([pertanyaan])
    skor = cosine_similarity(q, matriks)[0]
    urutan = skor.argsort()[::-1][:top_k]
    return [(potongan[i], skor[i]) for i in urutan]


def jawab(pertanyaan, hasil):
    konteks = "\n\n".join(teks_p for teks_p, _ in hasil)
    prompt = (
        "Jawab pertanyaan berikut HANYA berdasarkan konteks. "
        "Kalau jawabannya tidak ada di konteks, bilang tidak ditemukan.\n\n"
        f"Konteks:\n{konteks}\n\nPertanyaan: {pertanyaan}"
    )
    respon = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return respon.choices[0].message.content


if __name__ == "__main__":
    teks = baca_pdf("materi.pdf")
    potongan = potong_teks(teks)
    print("Jumlah potongan:", len(potongan))

    while True:
        pertanyaan = input("\nTanya apa? (ketik 'q' untuk keluar) ")
        if pertanyaan.lower() == "q":
            break
        hasil = cari_potongan(pertanyaan, potongan)
        print("\nJawaban:\n", jawab(pertanyaan, hasil))