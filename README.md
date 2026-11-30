# Mini RAG: Tanya Jawab dari PDF

Program Python sederhana yang menjawab pertanyaan berdasarkan isi file PDF, memakai konsep RAG (Retrieval-Augmented Generation).
Dibuat untuk tugas pengganti "Satu Insight Webinar, Satu Langkah Karier".

## Cara kerja
1. Membaca teks dari PDF (`pypdf`)
2. Memotong teks menjadi potongan 500 karakter dengan overlap 100
3. Mencari 3 potongan paling mirip dengan pertanyaan (TF-IDF + cosine similarity, `scikit-learn`)
4. Mengirim potongan tersebut + pertanyaan ke model bahasa lewat Groq API, lalu menampilkan jawabannya

## Cara menjalankan
```bash
python -m venv venv
venv\Scripts\activate
pip install pypdf scikit-learn groq python-dotenv
```

Buat file `.env` berisi:
```
GROQ_API_KEY=isi_api_key_kamu
```

Taruh file PDF dengan nama `materi.pdf` di folder yang sama, lalu jalankan:
```bash
python rag.py
```

## Catatan
- Pencarian TF-IDF hanya mencocokkan kata, bukan makna, jadi hasil pencarian kadang meleset.
- Pengembangan lanjutan: memakai embedding dan memasang ke aplikasi web.