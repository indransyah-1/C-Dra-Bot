import torch
import numpy as np
import faiss
import gradio as gr
from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM, pipeline

# ==========================================
# BAGIAN 1: Inisialisasi Jina-Embeddings-v3
# ==========================================
print("Memuat Jina-Embeddings-v3 (Encoder)... ini mungkin memakan waktu beberapa saat.")
embed_model_id = 'jinaai/jina-embeddings-v3'

embed_tokenizer = AutoTokenizer.from_pretrained(embed_model_id, trust_remote_code=True)
embed_model = AutoModel.from_pretrained(embed_model_id, trust_remote_code=True)
embed_model.eval()

def get_embeddings(texts, task="text-matching"):
    """Fungsi untuk menghasilkan embedding dari teks menggunakan Jina V3."""
    inputs = embed_tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        outputs = embed_model(**inputs, task=task)
        embeddings = outputs.last_hidden_state[:, 0, :] # Ambil token CLS
        embeddings = embeddings / torch.norm(embeddings, dim=1, keepdim=True) # Normalisasi
    return embeddings.cpu().numpy()

# ==========================================
# BAGIAN 2: Membuat Basis Pengetahuan (Vector Database)
# ==========================================
print("Menyiapkan Basis Pengetahuan...")
knowledge_base = [
    "Kebijakan cuti perusahaan: Setiap karyawan berhak mendapatkan 12 hari cuti tahunan.",
    "Jam kerja perusahaan adalah dari pukul 09:00 hingga 17:00 WIB, Senin sampai Jumat.",
    "Klaim asuransi kesehatan dapat dilakukan dengan mengisi formulir di portal HR dan melampirkan kuitansi asli.",
    "Untuk mereset password email, hubungi tim IT di nomor ekstensi 1234."
]

doc_embeddings = get_embeddings(knowledge_base, task="retrieval.passage")
dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatIP(dimension) 
index.add(doc_embeddings)

# ==========================================
# BAGIAN 3: Inisialisasi Model Generatif
# ==========================================
print("Memuat Model Generatif (Decoder)...")
gen_model_id = "Qwen/Qwen2.5-0.5B-Instruct"
gen_tokenizer = AutoTokenizer.from_pretrained(gen_model_id)
gen_model = AutoModelForCausalLM.from_pretrained(gen_model_id, torch_dtype=torch.float16)

pipe = pipeline(
    "text-generation", 
    model=gen_model, 
    tokenizer=gen_tokenizer, 
    max_new_tokens=150,
    device_map="auto"
)

# ==========================================
# BAGIAN 4: Logika Proses Chat (RAG)
# ==========================================
def chat_logic(message, history):
    """
    Fungsi ini dipanggil oleh UI Gradio setiap kali pengguna mengirim pesan.
    Parameter 'history' menyimpan riwayat chat (bisa digunakan untuk konteks tambahan jika diperlukan).
    """
    # 1. Ubah pertanyaan user menjadi embedding
    query_embedding = get_embeddings([message], task="retrieval.query")
    
    # 2. Cari dokumen paling relevan (Vector Search)
    distances, indices = index.search(query_embedding, k=1)
    retrieved_context = knowledge_base[indices[0][0]]
    similarity_score = distances[0][0]
    
    # Ambang batas keyakinan (similarity threshold)
    if similarity_score < 0.3:
        return "Maaf, saya tidak menemukan informasi mengenai hal tersebut di dalam pedoman perusahaan."
    
    # 3. Rakit prompt instruksi untuk LLM
    prompt = f"""Gunakan konteks berikut untuk menjawab pertanyaan pengguna secara ramah, singkat, dan jelas dalam bahasa Indonesia.
    
Konteks: {retrieved_context}

Pertanyaan: {message}

Jawaban:"""

    # 4. Hasilkan teks balasan
    output = pipe(prompt, return_full_text=False, do_sample=False)
    return output[0]['generated_text'].strip()

# ==========================================
# BAGIAN 5: Membangun UI dengan Gradio
# ==========================================
print("Menyiapkan Antarmuka Pengguna (UI)...")

# Menggunakan Gradio ChatInterface yang sudah dioptimalkan untuk UI chatbot
demo = gr.ChatInterface(
    fn=chat_logic,
    title="🤖 Chatbot HR Perusahaan",
    description="Saya adalah asisten AI yang ditenagai oleh Jina-Embeddings-v3 dan Qwen. Tanyakan saya tentang **cuti, jam kerja, asuransi, atau IT support**.",
    theme="soft", # Pilihan tema: 'default', 'glass', 'soft', 'monochrome'
    examples=[
        "Berapa hari jatah cuti saya dalam setahun?",
        "Bagaimana cara klaim asuransi kesehatan?",
        "Saya lupa password email, harus lapor ke mana?"
    ],
    retry_btn=None,
    undo_btn="Hapus Pesan Terakhir",
    clear_btn="Bersihkan Obrolan"
)

# Jalankan aplikasi
if __name__ == "__main__":
    print("Membuka server lokal untuk UI...")
    demo.launch(share=False) # Ubah share=True jika ingin membuat link publik sementara
