# Goal

Enes'in sıradaki ML/AI araştırma projesi seçilmiş ve başlatılmış olacak. Seçim havadan değil,
çürütülmüş adaylardan yapılacak: her aday adı konmuş açık bir veri kümesi, bir baseline, bir
null modeli, bir metrik ve **sayılar görülmeden sabitlenmiş** bir kill kriteri taşıyacak.
Bitiş noktası bir okuma listesi değil, koşmaya başlamış bir proje.

Enes'in iki hedefi aynı anda geçerli: **CV/portfolyo değeri** ve **gerçek öğrenme**. Bir aday
birinde güçlü öbüründe zayıfsa, bu gizlenmeyecek, yazılacak.

# Tasks

- [x] 1. particlenet-jet-tagging işini durdur ve kaybolmayacak şekilde park et.
      (Arşiv: `.continuum/archive/particlenet-*.md`. Hafıza: [[particlenet-paused]].)
- [x] 2. Enes'e yön sorularını sor. Cevaplar: çıktı = **sıradaki proje adayları**;
      alanlar = **bilimsel ML + LLM/ajan sistemleri + temel ML** (üçü de); amaç =
      **hem CV hem öğrenme**; derinlik = **derin çok-ajanlı** (açık izin verildi).
- [ ] 3. Derin araştırma workflow'unu koştur ve sonucu Enes'e sun.
      Run ID `wf_2512f414-94c`. 14 ajan: 3 alan taraması + repo iz analizi → alan başına
      3 aday → aday başına iki çürütme merceği (fizibilite, değer) → sentez.
- [x] 4. Enes seçti: **#1 ve #3, paralel.**
- [ ] 5. **Proje A — T1 manşet marjlarının denetimi** (`structure-first-ml`).
      - [x] 5a. Kusuru kaynaktan doğrula. Bulunan: nokta tahminleri **geçerli** (kat kümeleri
            gerçekten aynı; `evaluate` `StratifiedKFold(random_state=SEED)` kullanıyor ve tüm
            varyantlar aynı 2.999/2.375 nesnede), ama **aralık yok** ve `evaluate` kat başına
            skorları atıyor, yani çıktılardan geri kazanılamıyor. Ayrıca **daha büyük ikinci
            kusur**: lead-lag marjı öznitelik sayısıyla karışmış (90 → 1020 sütun).
      - [x] 5b. `src/audit_headline_margins.py` yazıldı. Ölçütler (R1-R4) koşmadan önce
            docstring'e sabitlendi. Duman testi geçti.
      - [ ] 5c. Tam koşu: Gaia + ZTF, 50 eşleştirilmiş kat, 6 blok. (~3 saat, arka planda)
      - [ ] 5d. Kuadratik varyasyon ablasyonu: dokuz (ko)varyasyon skaleri düz depth-4'e
            eklenince Gaia'nın +0.113'ü tekrar üretiliyor mu?
      - [ ] 5e. Lomb-Scargle ölçülmüş-periyot kolu (`LombScargle` repoda hiç geçmiyor).
      - [ ] 5f. Sonucu README'ye yaz — geri çekme gerekiyorsa geri çekerek.
- [x] 6. **Proje B — MAST arıza taksonomisi geri-çevrimi: KAPI KAPANDI, proje düştü.**
      Ölçülen (ajan, `scratchpad/mast/gate_summary.json`): yayımlanan sürümde insan etiketli
      **yalnız 19 iz** var; bunların **yalnız 5'i** 1.242 izlik LLM etiketli kümeye
      eşleşiyor (kalan 14'ü o kümede hiç yok — farklı zaman damgaları, hiç anotasyonlanmamış).
      5 iz üzerinde **14 modun 0'ı tanımlanabilir**: her modda TP=0, Youden indeksi ≤ 0 ve
      Wilson aralıkları [0, 0.79]'a kadar yayılıyor. Rogan-Gladen paydası sıfırdan
      ayrılamıyor. Çerçeve karşılaştırması da imkânsız: eşleşen izlerde çerçeve başına en
      fazla 3 iz var. Bu bir eşleştirme tekniği sorunu değil, sert veri sınırı.
      **Kapı testi 12 dakika sürdü ve 3 haftalık bir projeyi iptal etti.**
- [x] 7. **Proje B yerine Stargazer kapı testi: KOŞTU VE BULGU ÜRETTİ.**
      Not verici iki bağımsız kaynaktan alıntılandı: makale arXiv:2604.15664 §3.3 (varlığı
      ve yazarları doğrulandı) ve kod `github.com/AIPS-UofT/Stargazer`,
      `stargazer/env.py::RvEnv._evaluate_success`. Dört ölçüt AND'leniyor:
      `ok_rms` (RMS ≤ 1,5 × medyan bildirilmiş σ), `ok_delta_bic` (ΔBIC/N > 0),
      `ok_match` (S ≥ 0,8), `ok_count`.
      **Kapı 1 — gerçek değerin kendisi kendi not vericisinden 20/20 GEÇEMİYOR.**
      `ok_rms` 0/20; RMS toleransı medyan **5,3 kat** aşıyor (aralık 1,7×–64×).
      **Kapı 2 — benchmark'ın KENDİ ileri modeliyle, gerçek değerden başlatılan, gezegen
      sayısı bilinen en küçük kareler uyumu da 0/20 geçiyor** (`ok_rms` 2/20, `ok_match` 3/20).
      Sebep: 20 gerçek görevin hepsinde `sigma_jitter_ms = 0.0` ve `ok_rms` toleransı
      ajanın bildirdiği jitter'a **hiç bakmıyor** — yalnızca BIC bakıyor. Yani doğru gürültü
      modellemesi bu kapıyı kurtaramıyor, kapı yapısal olarak kapalı.
      **Alet kontrolü geçti:** aynı prosedür 10 sentetik Easy görevde 10/10, dört ölçütte de.
      Yani kusur harness'ta değil.
      Yan bulgu: repo README'si `ΔBIC > 10` diyor, makale ve kod `ΔBIC/N > 0` uyguluyor —
      README yanlış, ama ölçütü **kolaylaştırdığı** için benchmark aleyhine değil.
- [ ] 8. **Stargazer bulgusu yazıya dökülecek mi?** Enes karar verecek. Bir RNAAS notu ya da
      kısa bir teknik rapor boyutunda. Önce eksikler kapatılmalı: Medium/Hard sentetik
      katmanlar test edilmedi, oracle uyumu tek başlangıçlı (çoklu başlangıç `ok_match`'i
      biraz iyileştirebilir ama `ok_rms` gerçek değerde bile düşüyor, o yüzden sonucu
      değiştirmez).

# Definition of done

Görev 3-4 için: `outputs`/sohbette 4-5 projelik sıralı kısa liste var; her satırında veri
kaynağı, baseline + null, metrik, kill kriteri, hafta tahmini ve **hayatta kalan itiraz** yazılı.
Enes birini seçmiş.

Görev 5 için: seçilen projenin reposu kurulmuş, verisi indirilmiş ve doğrulanmış, ilk baseline
sayısı ölçülmüş. O noktada bu dosya o projenin planına dönüşür.

# Boundaries

- **particlenet-jet-tagging'e kendiliğinden dönme.** Enes 2026-08-11'de durdurdu:
  "ben pek gerekli bulmuyorum". Arşivdeki plan uykuda; ancak Enes adıyla isterse açılır.
- **science-cold-cases PRIVATE kalır.** Public yapma, Pages açma önerme. Enes'in açık kararı.
- Commit mesajlarına AI atıfı eklenmez. Git kimliği `en970` / `enesozile@gmail.com`;
  `-c user.name` / `-c user.email` ile override edilmez.
- Araştırma çıktıları (README, rapor, site) **İngilizce**; Enes'le iletişim **Türkçe**.
- Donanım kısıtı her öneride geçerli: Apple MPS dizüstü, CUDA yok, `torch_cluster`/`knn_graph`
  import edilemiyor, ~14 GB boş disk. Yedek compute: Colab free, Kaggle (token hazır).
- Bir proje **haftalarla** ölçülebilir olmalı, aylarla değil.
- Kill kriterleri sayılar görülmeden sabitlenir; negatif sonuç yayımlanır, silinmez.
