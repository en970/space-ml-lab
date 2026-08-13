# DURDURULDU — 2026-08-11

Enes bu işi durdurdu: "ben pek gerekli bulmuyorum". Yeni yön: ML/AI araştırması.
**Kendiliğinden devam ETTİRME.** Enes açıkça "particlenet'e dön" demedikçe bu plan uykuda.

Bırakıldığı yer temiz ve çalışır durumda. Kalan tek adım koşuları başlatmaktı:
`python src/run_pilot.py` → `python src/run_main.py` → `python src/aggregate.py`.
Kod **commit edilmedi** (Enes istemedi); `particlenet-jet-tagging` çalışma ağacında duruyor.
`data/jetnet30/` 429 MB yer kaplıyor, `.gitignore`'da, `src/prepare_jetnet30.py` ile yeniden
üretilebilir — disk sıkışırsa silinebilir.

# Sıradaki adım (yalnızca bu iş yeniden açılırsa)

Veri hazır ve doğrulanmış, kod duman testinden geçti. Kalanlar:

1. **Pilot:** `python src/run_pilot.py` → `outputs/pilot_summary.json`.
   200k jet, 15 epoch, raw3 kolu, LR {3e-4, 1e-3, 3e-3} × 3 mimari = 9 hücre.
   Çıktı KILL-3'ü kendi karara bağlıyor (`kill3.triggered`) ve mimari başına en iyi LR'yi verir.
2. **Ana koşu:** `python src/run_main.py` — pilotun LR'leriyle 3 mimari × 2 kol × 5 tohum
   (KILL-3 tetiklendiyse 3 tohum + yalnız raw3). Var olan hücreleri atlar, yarıda kesilirse
   kaldığı yerden devam eder.
3. **Toplama:** `python src/aggregate.py` → 5 tohumluk ortalama ± std, parametre sayıları,
   sınıf başına arka plan reddi, KILL-1 ve KILL-2 kararları.
4. **KILL-1 kontrolü** `aggregate.py` içinde otomatik: Deep Sets raw3, tam veriyle v2'nin
   %70.5'ini geçmeli. (Not: v2'nin %70.5'i eng5 öznitelikleriyleydi; ölçüt yine de plandaki
   gibi uygulanıyor, bu fark çıktıya "caveat" olarak yazılıyor.)

Ayrıntılı plan ve kill kriterleri: `.continuum/PLAN.md`. Denetim tablosu: `.continuum/AUDIT.md`.

# Tamamlananlar

- **Denetim (3 tur, 30 kalem)**, **ultracode workflow**, **profil README düzeltmesi**,
  **particlenet README düzeltmesi** (commit 9a184ad), **`.gitignore`** (commit aa381ce),
  **Kaggle CLI** — hepsi önceki oturumda bitti, ayrıntı aşağıdaki "Bilinmesi gerekenler"de.
- **Yeni Kaggle token yazıldı** (`~/.kaggle/access_token`, `KGAT_ffba…`), `kaggle datasets
  list -s jetnet` ile doğrulandı. **Bu token da sohbete yapıştırıldı → yine yakılmış sayılmalı.**
- **`src/prepare_jetnet30.py`** yazıldı. Zenodo 6975118'den `jetnet` paketiyle çeker,
  `data/jetnet_raw/`'a hdf5 indirir, `data/jetnet30/`'a yoğun float32 `.npy` yazar
  (particles `(N,30,4)`: etarel/phirel/ptrel/mask; labels int64). Split 0.7/0.15/0.15, seed 42.
  Doğrulama: şekil, sınıf dengesi (±2 puan), NaN/inf, maskenin ikili ve **bitişik** olması,
  dolgu yuvalarının tam sıfır olması, gerçek parçacıklarda pt>0, jet başına parçacık sayısı.
  Sorun varsa exit 1 + ham dosyaları saklar. Temizse hdf5'leri siler (~422 MB kalır).
  Normalizasyon istatistikleri **yalnız train** üzerinden, iki kol için de (`raw3`, `eng5`).
- **`src/models.py`** yazıldı ve öz-testi geçti. Üç model, hepsi yoğun + maske tabanlı,
  `torch_cluster`/`knn_graph` YOK. **Ölçülmüş parametre sayıları (100k hedef):**
  raw3 → mlp 100,175 / deepsets 100,469 / transformer 100,549;
  eng5 → mlp 100,127 / deepsets 99,515 / transformer 100,693. Hepsi %±0.7 içinde.
  `build_matched()` genişliği bisect'le çözer ve toleransı tutturamazsa **hata fırlatır**.
  Transformer'ın genişlik ızgarası kaba (n_heads'e bölünmeli) olduğu için ikinci bir knob
  (`d_ff`) ile kalan boşluk kapatıldı — yoksa %4 eksik kapasiteyle yarışıyordu.
  Normalizasyon LayerNorm: yoğun `(B,30,C)` blokta BatchNorm sıfır dolguyu istatistiğine katardı.
  Transformer katmanı `nn.TransformerEncoderLayer` değil, elle yazılmış pre-norm katman —
  fused fast-path'in maske davranışı backend'e göre değişiyor, Metal'de şansa bırakılmadı.
- **`src/train_jetnet30.py`** yazıldı. Tek hücre = (mimari, kol, tohum, LR). AdamW + OneCycleLR,
  **en iyi doğrulama epoch'u** seçilir (v1/v2 son epoch'u raporluyordu), test metriği ayrı
  bölmeden. Metrikler: doğruluk, macro OVR AUC, **sınıf başına arka plan reddi** (1/eps_B,
  eps_S = %50 ve %30), gerçek throughput. Her hücre `outputs/runs/*.json` yazar.
- **`src/run_pilot.py`**, **`src/run_main.py`**, **`src/aggregate.py`** yazıldı.
  Pilot LR taraması + throughput ölçümü + **KILL-3 kararını kendi verir**. Ana koşu
  yapılandırmayı pilottan okur, hücre hücre devam ettirilebilir. Toplama KILL-1/KILL-2'yi
  eşiği dosyada sabit tutarak değerlendirir.
- **Veri indirildi ve doğrulandı:** 880.000 jet (train 616k / valid 132k / test 132k),
  sınıf dengesi ±0,9 puan, NaN/inf yok, maske bitişik, dolgu tam sıfır. 429,4 MB.
- **Sessiz veri bozulması bulundu ve kapatıldı:** MPS'te sayfalanabilir CPU belleğinden
  `.to(device, non_blocking=True)` kopyası yarış durumu yaratıyor — çekirdek staging
  arabelleğini kopya inmeden okuyor. 40 eğitim adımının 38'inde kayıp NaN'a düşüyordu ve
  **kayıp eğrisinde sebebini gösteren hiçbir şey yoktu**; belirti yalnızca eval'de
  `roc_auc_score`'un "Input contains NaN" hatası olarak görünüyordu. Bloklayan kopyaya
  geçildi, gerekçesi koda yorum olarak yazıldı. MPS'te bu kalıbı bir daha kullanma.
- **Duman testi geçti** (3 mimari × 2 epoch × 20k jet). Ölçülen hızla tek Transformer tohumu
  tam veride 60 epoch'ta **~1,1 saat** → KILL-3 eşiğinin (3 saat) altında görünüyor, ama bu
  pilotla doğrulanmadı.

# Bilinmesi gerekenler

- **KIOXIA erişimi HÂLÂ kapalı.** Belirti: `mount`/`df`'te bağlı görünür, `ls` `EPERM` verir.
  Boş çıktıyı "veri yok" diye okuma. Veri artık yerelde, SSD'ye ihtiyaç yok.
- **Yerel disk dar:** ~14 GB boş. Ham hdf5 (~436 MB) ön-işleme sonrası siliniyor.
  `data/` `.gitignore`'da, commit'e sızmaz.
- **Doğrulanmış kusur (yeniden koşunun sebebi):** `outputs/run_summary.json` vs
  `run_summary_v2.json` — v1'de GNN +0.0117 kazanıyor, v2'de 0.0082 kaybediyor, **işaret
  dönüyor**. `SEED = 0` ikisinde de, LR 1e-3 sabit, scheduler yok, 15 epoch. v1→v2 arasında
  aynı anda üç değişiklik: 20k→30k jet, 3→5 öznitelik, statik→dinamik kNN. Parametre sayısı
  hiç raporlanmamış, ParticleNetV2 ~2 kat kapasiteli.
- **Aynı-benchmark referansı %75.08** (Bassa ve ark., JINST 20 P09032 (2025),
  arXiv:2508.10034; 850k jet, 5 sınıf, ama **jet görüntüsü** temsiliyle). "Yayımlanmış
  ParticleNet ~%90+" ifadesi yanlış ölçüttü, düzeltildi.
- **Workflow'un "yayımlanmış tabloda boş hücre" gerekçesi ÇÜRÜTÜLDÜ** (JetFormer JetNet değil,
  JetClass/HLS4ML kullanıyor). Bu yüzden KILL-1 **iç tutarlılık testine** çevrildi.
- **Bir sayıyı özetten değil kaynaktan oku.** Kural: [[verify-every-step-before-commit]].
- Enes'in tercihi: **otomatik çalış, gereksiz soru sorma.** Manuel adım gerekiyorsa tek ve net.
- **Bu dosya bir kez bozuldu** (52.000 satıra şişti): `t.replace(t[t.index(a):t.index(b)], ...)`
  kalıbı içeriği özyinelemeli çoğalttı. Güncellerken bu kalıbı KULLANMA; dosyayı baştan yaz.
- Commit mesajlarına AI atıfı eklenmez.

# Son güncelleme

2026-08-11
