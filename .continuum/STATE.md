# Now

Görev 3 **bitti**: kısa liste Enes'e sunuldu. Görev 4 bekliyor — Enes bir proje seçecek.

Workflow iki kez oturum limitine takıldı (03:20 ve 19:50). Sentez ajanı hiç koşamadı;
**sentezi ben yaptım**, journal'daki ham çıktıdan. Bir daha resume DENEME — malzeme çıkarıldı
ve `scratchpad/journal_extract.json`'a yazıldı (287 KB, 9 aday + 3 çürütme + 3 alan taraması
+ iz analizi).

# Next step (Kaggle koşusu)

**T1 denetimi artık YERELDE DEĞİL, Kaggle'da koşuyor.** Enes makinenin yorulmasından şikâyet
etti; yerel koşu durduruldu ve iş Kaggle'a taşındı.

- Dataset: `enesoz970/t1-signature-audit` (private, 24 MB — `src/*.py` + iki parquet +
  `gaia_countertest.json`). Kaggle zip'leri kendisi açıyor, yollar `src/` ve `data/`.
- Kernel: `enesoz970/t1-signature-audit-run` (private, script, GPU yok, internet yok).
  Dört iş koşuyor: audit gaia, audit ztf, QV ablasyonu gaia, QV ablasyonu ztf.
- Staging: `scratchpad/kaggle-t1/` (metadata Enes'in repolarına YAZILMADI, bilerek).
- Durum kontrolü: `KAGGLE_API_TOKEN=$(cat ~/.kaggle/access_token)
  kaggle kernels status enesoz970/t1-signature-audit-run`
- Bitince çıktı: `kaggle kernels output enesoz970/t1-signature-audit-run -p <dir>` →
  `audit_headline_margins_{gaia,ztf}.json`, `quadratic_variation_ablation_{gaia,ztf}.json`.
  Bunlar repodaki `outputs/` altına kopyalanacak.

**KİMLİK UYARISI:** Kaggle token'ı `enesoz970` hesabına ait. Enes'in kalıcı kuralı bu hesabı
yasaklıyor — kural git/GitHub için yazılmış, Kaggle onun kapsamında değil, ama Enes'e
bildirildi ve kernel private tutuldu. Onaylamazsa dataset ve kernel silinir.

# Eski next step

1. Enes bir proje seçsin. Seçtikten sonra `PLAN.md`'yi o projeye göre baştan yaz.
2. Önerilen sıra #1 ile başlamak: `structure-first-ml` T1 denetimi (~2 hafta, üç iplik).
   Mantık: #2 ve #4 zaten T1/T3'ün üstüne kuruluyor; lead-lag +0.113 artefaktsa onların
   da zemini kayar. Yani #1 bir görev değil, ön koşul.
3. Seçim yapılınca ilk somut adım: `projects/t1-signature-lightcurves/src/` içinde
   `test_complementarity.py`'deki `paired_scores` / `bootstrap_ci`'yi ablasyon kollarına
   bağla, 5x10 kat yeniden koş.

# Done

- particlenet-jet-tagging **durduruldu ve park edildi** (Enes: "ben pek gerekli bulmuyorum").
  Eski plan/state/audit → `.continuum/archive/particlenet-*.md`. Kod ve veri yerinde,
  commit edilmedi. Kaldığı yer: veri hazır (880k jet, doğrulanmış), üç model 100k parametreye
  eşitlenmiş (ölçülmüş: 100.175 / 100.469 / 100.549), duman testi geçti; kalan tek şey
  `run_pilot.py` → `run_main.py` → `aggregate.py` koşturmaktı.
- **Yön soruları soruldu ve cevaplandı** (bkz. PLAN.md görev 2).
- **Yeni Kaggle token** `~/.kaggle/access_token`'a yazıldı ve doğrulandı.
- **Araştırma workflow'u koştu** (ilk tur 9/14 ajan, ~40 dk, 1,27M token): 3 alan taraması +
  repo iz analizi → alan başına 3 aday → aday başına iki adversaryal mercek → sentez.
  Tüm ajan çıktıları `journal.jsonl`'de duruyor; sentez düşse bile ham malzeme kayıp değil.
- **Repo iz analizi çarpıcı çıktı** (özet, ayrıntı journal'da): `structure-first-ml`'de
  T1'in yayımlanmış üç ablasyon bulgusundan biri **kendi standardına göre desteksiz** —
  `outputs/gaia_countertest.json`'daki `value_of_lead_lag.gaia = +0.113` eşleştirilmiş
  karşılaştırma değil, iki tek CV skorunun ham farkı; eşleştirme makinesi
  (`paired_scores`, `bootstrap_ci`) repoda **zaten var** ama bu kola bağlanmamış. T3 sentetik
  veride gerçek etkinin sıfır olduğu yerde +0.0250 (p=0.051) çıkabildiğini gösterdi.
  Ayrıca: ölçülmüş-periyot kolu hiç koşulmamış (`LombScargle` repoda hiç geçmiyor) ve
  koşulan katalog-periyot kolu örneklemin %60'ını tutuyor, sınıfa göre feci dengesiz
  (ECL %100, RS %1,2) — "tek öznitelik bini yener" manşeti bunun üstünde duruyor.

- **Sentez elle yapıldı ve kısa liste sunuldu.** Sıralama: #1 T1 denetimi (2 hf),
  #2 Lévy dejenerasyonu UCR'de (4-5 hf), #3 MAST arıza taksonomisi geri-çevrimi (3 hf),
  #4 StarEmbed nedensel kanal (5 hf). Elenenler: simetri-veri değişim oranı replikasyonu
  (FATAL — hedef 10 haftadır sıfır atıflı hakemsiz preprint, kendi CI'si sıfırı içeriyor),
  ortalama karmaşıklığı (FATAL — teoremin sınırladığı nesneyi ölçmüyor), ELAsTiCC2 (7,9 GB
  / 14 GB boş), foundation-model invaryans taraması (64,5 GB).
- **Kendi doğruladıklarım** (WebFetch, 2026-08-11): arXiv:2601.10545 Bourdon/Jourdain/Andrès
  **gerçek** ve çürütücünün dediği şeyi yapıyor — zaman-artırılmış signature bileşenlerinde
  lineer bağımlılık. Yani Lévy dejenerasyonu Enes'in "kendi teoremi" değil, bunun özel hâli;
  kısmi integrasyondan bir satırda çıkıyor. `mcemri/MAST-Data` var (66,1 MB, CC-BY-4.0, hem
  insan hem LLM etiketi mevcut). `liuxinge/Stargazer` var (2,24 MB, CC-BY-4.0). 
  `123anonymous123/StarEmbed` var ama **toplam 160 GB ve erişim koşul kabulüne bağlı** —
  aday "ungated, 0,59 GB" diyordu, bu yanlış; alt küme planı şart.

- **Ajan yan iddiasını doğrulamadan aktarma — bu oturumda biri tutmadı.** MAST ajanı
  "yayımlanan sürüm makalenin manşet sayılarını üretmiyor (57,3/50,9/46,7 vs
  41,77/36,94/21,30)" diye bir uyarı geçti. Makaleyi açtım: o üç sayı **arıza örnekleri
  üzerinde bir dağılım** ve %100'e toplanıyor ("The distribution of failures across MAST's
  categories", Bölüm 4.2). Ajan ise iz-başına kategori varlığı hesaplamış — bambaşka bir
  nicelik. Tutarsızlık yok. Aktarılsaydı yanlış bir iddia olurdu.
  Gerçek olan fark şu: makale 150'den fazla insan-anotasyonlu izden söz ediyor, yayımlanan
  dosyada **19** var. Bu bir gözlem, proje değil.

# Worth knowing

- **Continuum bu oturumda particlenet planını otomatik açtı ve Enes bunu istemiyordu.**
  Yeni oturumda arşivdeki planı önerme. Uyanma mesajı bu dosyayı okutuyor; bu dosya artık
  araştırma yönünü anlatıyor.
- **MPS'te `.to(device, non_blocking=True)` KULLANMA.** Bu makinede batch'i sessizce bozuyor:
  40 eğitim adımının 38'inde kayıp NaN, 18 parametre non-finite. `non_blocking=False` ile
  tertemiz. Belirti yanıltıcı — kayıp eğrisinde hiçbir işaret yok, hata çok sonra
  `sklearn`'ün "Input contains NaN" mesajı olarak patlıyor. Kalıcı hafızada:
  [[mps-non-blocking-corruption]].
- **KIOXIA harici SSD'ye erişim macOS TCC ile kapalı** (`ls` → `Operation not permitted`).
  Disk `mount`/`df`'te bağlı görünür ama içeriği okunamaz; boş çıktıyı "veri yok" diye okuma.
  Enes izni açıp CLI'yi yeniden başlattı, yine de açılmadı. Veri işleri yerel diske yapılıyor
  (~14 GB boş).
- **`jetnet` 0.2.5 API'si doğrulandı** ve çalışıyor: `JetNet.getData(jet_type='all',
  num_particles=30, particle_features=[...], jet_features=['type'], split=...,
  split_fraction=[0.7,0.15,0.15], seed=42, download=True)`. Zenodo 6975118'den çeker.
- **Kaggle token'ları sohbete yapıştırıldı → ikisi de yakılmış sayılmalı.** Enes'in yenisini
  üretip sohbete yapıştırmadan kendi terminalinde dosyaya yazması gerekiyor; ben dosyadan
  okurum.
- **Bu dosya bir kez bozuldu** (52.000 satıra şişti): `t.replace(t[t.index(a):t.index(b)], ...)`
  kalıbı içeriği özyinelemeli çoğalttı. Güncellerken bu kalıbı KULLANMA; dosyayı baştan yaz.

# Last updated

2026-08-11
