# Now

**T1 denetimi BİTTİ.** Kaggle koşusu (kernel v4) 4,6 saatte dört işi de `returncode 0` ile
tamamladı; sonuçlar `structure-first-ml`'in `outputs/` dizininde ve commit'lendi.

Manşet şu: **denetim manşetleri çürütmedi, doğruladı.** Ayrıca yeni bir bulgu çıktı
(aşağıda P-A).

# Sonuçlar

**Kontrol:** Kaggle'daki Gaia denetimi, 11 Ağustos'ta yerelde koşulan ve commit'lenen
dosyayı **birebir** yeniden üretti — yedi kontrastın ortalaması, CI'si, p'si aynı; sadece
`elapsed_s`, `build_seconds`, `generated_utc` farklı. Kaggle ~2,1 kat yavaş.

**ZTF denetimi** (50 eşleştirilmiş kat, 2.375 nesne, 8 sınıf) — Gaia ile aynı hüküm,
R4 altında hiçbir geri çekme yok:
- `value_of_lead_lag` +0.0295 [+0.0241, +0.0345], 47/50 kat (yayımlanan 0.0246)
- `dimension_alone` −0.0538 → genişlik doldurmak ZARAR veriyor, kazanç öznitelik sayısı değil
- `lead_lag_over_matched_width` +0.0833, 50/50 → gürültüye karşı kazanç yayımlanandan büyük
- `lead_lag_at_plain_width` −0.0430, 1/50 → kazanç genişliğinden ayrılamıyor (Gaia'da da öyle)
- `value_of_keeping_duration` +0.0612 [+0.0544, +0.0683]; yayımlanan 0.0688 önceden
  belirlenmiş 0.02 toleransı içinde ama 50-kat aralığının **hemen dışında** — 5 katlık
  nokta tahmininin yaptığı şey, kural ihlali değil.

**QV ablasyonu** (yeni, ilk kez koştu) — iki iz P-A'da AYRILIYOR:
- P-A (derinlik 2'de plain+Q ile lead-lag ayırt edilemez olmalı, T3'ün özdeşliği):
  **ZTF'de tutuyor** (−0.0037, CI sıfırı içeriyor), **Gaia'da DÜŞÜYOR** (−0.0066,
  CI [−0.0096, −0.0035], sıfırı dışlıyor; lead-lag plain+Q'nun biraz ALTINDA).
- P-B duyarlılık kontrolü iki izde de geçiyor → Gaia'daki düşüş duyarsızlık artefaktı değil.
- P-C (derinlik 4): Q, lead-lag marjının **%78'ini (ZTF) / %69,4'ünü (Gaia)** geri kazanıyor;
  Q'dan sonraki artık iki izde de çözünür ve pozitif (+0.0065 / +0.0349).
- Okuma: derinlik 4'te lead-lag'in getirdiğinin çoğu kuadratik varyasyon, ama hepsi değil.
  Kâğıtta kesin olan özdeşlik ZTF fotometrisiyle temasa dayanıyor, Gaia'yla dayanmıyor —
  küçük ama çözünür. Bu teoremin düzeltmesi değil, teoremin varsayımlarıyla gerçek
  örnekleme arasındaki boşluk hakkında bir bulgu.

# Next step

1. **Yazım.** Bu üç sonuç henüz sadece `outputs/` + commit mesajında. README / rapor / site
   T1 bölümü bunları anlatmıyor. Yapılacak iş bu.
2. Ölçülmüş-periyot kolu hâlâ hiç koşulmamış (`LombScargle` repoda hiç geçmiyor).
3. Kaggle dataset'i ve kernel'i (`enesoz970`) Enes onaylamazsa silinecek — aşağıdaki
   kimlik uyarısına bak.

# Kaggle koşu bilgisi (tekrar gerekirse)

- Dataset: `enesoz970/t1-signature-audit` (private, 24 MB — `src/*.py` + iki parquet +
  `gaia_countertest.json`). **Gerçek mount yolu:** `/kaggle/input/datasets/enesoz970/t1-signature-audit/`
  — kernel'in ilk sürümü `/kaggle/input/t1-signature-audit` varsaydığı için düştü;
  `Path.rglob()` olmayan dizinde sessizce boş döner. v4 artık `/kaggle/input` kökünden arıyor
  ve staging sonrası dosya varlığını denetliyor.
- Kernel: `enesoz970/t1-signature-audit-run` (private, script, GPU yok, internet yok), v4.
- Staging: `scratchpad/kaggle-t1/kernel/` (metadata Enes'in repolarına YAZILMADI, bilerek).
  Bu oturumun scratchpad'i: `.../7ff24cc9-6e93-4a6a-ad6c-5003b9ab8f14/scratchpad/kaggle-t1/`.
  `dataset/` alt dizini BOŞ — yeniden yüklemek gerekirse dosyalar `structure-first-ml`'den
  toplanmalı.
- Süreler: audit gaia 4991 s, audit ztf 4904 s, QV gaia 3306 s, QV ztf 3426 s.
  Kaggle CPU oturum sınırı 9 saat; toplam 4,6 saat sürdü, yani sınıra pay vardı.

**KİMLİK UYARISI:** Kaggle token'ı `enesoz970` hesabına ait. Enes'in kalıcı kuralı bu hesabı
yasaklıyor — kural git/GitHub için yazılmış, Kaggle onun kapsamında değil, ama Enes'e
bildirildi ve kernel private tutuldu. Onaylamazsa dataset ve kernel silinir.

# Eski next step (araştırma yönü seçimi)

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
  Malzeme çıkarıldı ve `scratchpad/journal_extract.json`'a yazıldı (287 KB, 9 aday +
  3 çürütme + 3 alan taraması + iz analizi). **Workflow'u resume DENEME.**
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
- **Kaggle dataset mount yolu varsayılmaz.** İki koşu tam olarak buna gitti. `/kaggle/input`
  kökünden `rglob` ile ara ve staging'den sonra beklenen dosyaların varlığını denetle;
  `rglob` olmayan dizinde hata değil boş liste döndürür.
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

2026-08-17
