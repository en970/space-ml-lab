# Yapılan işlerin denetimi

Ölçüt: **ne kurulmuş, ne ölçülmüş, ortada duran sonuç ne?** İddia değil, dosyadaki sayı.
Sınıflar: `FAYDALI` (ayakta duran bir sonuç var) · `SONUÇSUZ` (kurulmuş ama hükme
bağlanmamış) · `KUSUR` (belge işin gerçek durumunu yanlış gösteriyor) · `ARAŞTIRMA DEĞİL`.

## Tur 1 — space-ml-lab ve structure-first-ml

| # | İş | Sınıf | Ortada duran sonuç | Yeri |
|---|---|---|---|---|
| 1 | `archival-discovery-search` | FAYDALI | Dört rota ölçümle kapandı; kör arama pipeline'ı 19 tespit, hepsi <1″ astrometri; enjeksiyon-kurtarma ile %50 tamlık m≈26.1–26.9 | Public repo. Profil README'sine **konmayacak** (Enes'in kararı) |
| 2 | `structure-first-ml` T1 | FAYDALI | **Pozitif:** signature tamamlayıcı, birleşim 0.577 vs 0.562; gürültü kontrolü kazancın kapasiteden gelmediğini gösteriyor; sıra bilgisi depth 3'te, monoton zaman kanalında Lévy alanının dejenere olması sebebiyle | Profilde, öne çıkarılmış |
| 3 | `structure-first-ml` T3 | FAYDALI | lead-lag çürütüldü, nedensel kanallar çalışıyor | Profilde T1 ile birlikte anılabilir |
| 4 | `structure-first-ml` T2 | FAYDALI | Yöntem çalışıyor, yeni akıntı yok. Asıl çıktı **null modeli**: permütasyon null'ı 0.80 (işe yaramaz), düğüm-döndürmeli sideband null 7.48 | Repo içi; aşağıdaki KUSUR düzeltilmeli |
| 5 | `cms-dimuon-spectrum` | FAYDALI | 61.5M gerçek CMS olayı, 8 bilinen rezonans, PDG'ye <%1 | Profilde |
| 6 | `particlenet-jet-tagging` | FAYDALI | Kontrollü karşılaştırma: Deep Sets 70.5%/0.913, ParticleNet 69.7%/0.911 → kazanç kenarlardan değil özniteliklerden | Profilde |
| 7 | `space-ml-lab` p1 (Gaia kümeler) | FAYDALI | NGC 2516 kurtarıldı, Hunt & Reffert (2023) ile çapraz eşleşti — yöntem doğrulaması | space-ml-lab içinde |
| 8 | `space-ml-lab` p3 (radyo patlamaları) | FAYDALI | Gerçek e-CALLISTO verisinde CNN, doğrulama AUC ≈ 0.83 | space-ml-lab içinde |
| 9 | `space-ml-lab` p2 (SDSS anomali) | SONUÇSUZ | 4.990 spektrumda latent uzay sonucu var ama anomali sıralaması **hiç çapraz eşleştirilmemiş**; README'nin kendisi "keşif için cross-matching ve takip gerekir" diyor | Yöntem demosu olarak kalsın, keşif olarak sunulmasın |
| 10 | `space-ml-lab` p4 (TESS tuhaf yıldızlar) | SONUÇSUZ | 700 aday üretilmiş, **SIMBAD/VSX eşleştirmesi yapılmamış**. Hedefi "yeni değişkenleri VSX'e göndermek"ti — ki `archival-discovery-search` o rotanın kapalı olduğunu ölçtü (VSX Gaia'nın ~%80'ini taşıyor) | Hedefi güncellenmeli: VSX gönderimi artık geçersiz bir amaç |
| 11 | `space-ml-lab` p5 (monotransit) | SONUÇSUZ | `outputs/candidates.csv` **yalnızca başlık satırı — sıfır aday**. Enjeksiyon-kurtarma düzeneği kurulmuş ama taramanın sıfır vermesi null sonuç mu, yarım kalmış koşu mu belirtilmemiş | Ya "null sonuç" diye açıkça yazılmalı ya da tarama tamamlanmalı |
| 12 | `structure-first-ml` T4 (plaka topolojisi) | SONUÇSUZ | Kendi ifadesiyle "closed, negative… premise survived weakly", dört deney, pipeline kurulmamış | Kapalı say, öne çıkarma |
| 13 | **T2 belge kusuru** | KUSUR → **düzeltildi** | Bitmiş iş "pipeline under construction" görünüyordu ve README'de **sonuç bölümü hiç yoktu**; sayılar yalnızca commit mesajında ve JSON'daydı. Result bölümü yazıldı, üst tablo güncellendi. (4.517/3.727 sayıları eskimiş değil, "first version was wrong" kaydının parçası — dokunulmadı.) | Düzeltildi |
| 14 | `Equ-GNN` | ARAŞTIRMA DEĞİL | Kendi README'si "reference implementation" diyor, tam PDBbind'de rekabetçi olmadığını belirtiyor | Public kalsın, araştırma listesinde olmasın |
| 15 | `morphogen` | ARAŞTIRMA DEĞİL | Etkileşimli CA laboratuvarı — araç, bulgu değil | Public kalsın, araştırma listesinde olmasın |

## Tur 1'in iki asıl bulgusu

1. **Bitmiş iş yarım gösteriliyor.** T2 tamamlandı ve dürüst bir negatif üretti; public
   belgeler onu "in progress" ve eskimiş sayılarla gösteriyor. Profil için "çıktı yok gibi"
   şikâyetinin bir kaynağı bu.
2. **Üç proje hükme bağlanmamış** (p2, p4, p5). Hepsinde pipeline var, hiçbirinde
   "bulduk / bulamadık" cümlesi yok. p4'ün hedefi ise artık ölçümle geçersiz.


## Tur 2 — archival-discovery-search kalemleri, sayı doğrulaması, rapor kontrolü

| # | İş | Sınıf | Ortada duran sonuç | Yeri |
|---|---|---|---|---|
| 16 | Rota 1 — VSX doygunluğu | FAYDALI | Gaia DR3'ün 9.976.881 sınıflandırılmış değişkenine karşı VSX'te **8.016.792** kayıt → ~%80 emilmiş. Rotayı bir günde kapattı | Repo içi |
| 17 | Rota 2 — Gaia eşik-altı | FAYDALI | Anti-join ile **1.777.356** kaynak doğrulandı; her parlaklık kuşağında oran 0.915–0.941 (kontrolün *altında*), pozitif kontrol 2–3 kat | Repo içi |
| 18 | Rota 3 — SOHO/SWAN komet | SONUÇSUZ | "Cannot be assessed": sungrazer.nrl.navy.mil üç denemede reddetti. İşin kusuru değil ama hükme bağlanmamış tek rota | Açık yazılı; tekrar denenebilir |
| 19 | Rota 4 — düzensiz uydular | FAYDALI | 19 tespit / 5 gece / 2 teleskop / 2 gezegen, hepsi <1″; enjeksiyon-kurtarma %50 tamlık 26.85 (5σ)–26.14 (10σ); T⁶ arama duvarı | Repo içi |
| 20 | Alt-uç (a) kötü belirlenmiş yörüngeler | FAYDALI | İki-gece kuralı iş gördü: Ferdinand çürütüldü (6.7σ→3.0σ daha derin gecede), Neso doğrulandı (0.43″/0.44″, kontrol medyanı 0.62″) | Repo içi |
| 21 | Alt-uç (b) taranmamış alanlar | FAYDALI | 23 geceden 17 hedeflenmiş / 6 bağımsız; ayrım zamanda kaydırılmış null ile; derinlik×alan rotayı kapattı | Repo içi |
| 22 | `cms-dimuon-spectrum` sayıları | **doğrulandı** | 61.540.413 olayın tamamı işlenmiş (kapsama 1.0), 39.047.770 çift; 8 rezonans, en kötü artık %0.81, çoğu %0.2 altında | Profildeki ifade doğru |
| 23 | `particlenet-jet-tagging` sayıları | **doğrulandı** | v2: Deep Sets **0.705/0.913** vs ParticleNet **0.697/0.911** → GNN kaybediyor. Ölçek mütevazı: 30.000 jet, CPU, 15 epoch | Profildeki ifade doğru |
| 24 | 33 sayfalık raporun dürüstlüğü | **kusur yok** | Şüphelenmiştim, çıkmadı. P4 bölümü "triyaj aracı, adaya çevirmek çapraz eşleştirme gerektirir" diyor; P5 bölümü AUC 0.998'in **sentetik** olduğunu ve gerçek veride "tespit değil aday" çıkacağını yazıyor | Rapora dokunulmayacak |

## Tur 2'nin bulgusu

**Raporlar dürüst; boşluk proje README'lerinde ve outputs'ta.** Her iki rapor da iddialarını
doğru sınırlıyor. Eksik olan: P5 bölümü gerçek veriye uygulamanın "aday" vereceğini söylüyor
ama **taramanın sıfır aday döndürdüğü hiçbir yerde yazmıyor**. Yanlış beyan yok, tamamlanmamış
kayıt var — Tur 1'deki T2 kusuruyla aynı aileden.


## Tur 3 — private repolar, kanal tekrar denemesi, yerleştirme eylemleri

| # | İş | Sınıf | Ortada duran sonuç | Yeri |
|---|---|---|---|---|
| 25 | `opg-lab` | ARAŞTIRMA DEĞİL | Tarayıcıda OPG'den 3B diş dizilimi; TypeScript, 13 MB, sunucusuz. README'si kendisi "tanı aracı değildir" diyor — ürün/araç | Private kalsın; araştırma listesine girmez |
| 26 | `depth-realtime` | ARAŞTIRMA DEĞİL | Tarayıcıda gerçek zamanlı monoküler derinlik, canlı demo sitesi var — araç/demo | Private kalsın; araştırma listesine girmez |
| 27 | `science-cold-cases` | SONUÇSUZ (tasarımı gereği) | Kendi ifadesiyle "research and brainstorming workspace, not a publication… everything here is a lead". Mezun olan çıktı yok — bu kusur değil, kabul edilmiş model | **Private kalacak** (Enes'in kararı). Sınıflandırıldı, dokunulmadı |
| 28 | SOHO kanalı — 4. deneme | SONUÇSUZ, **kalıcı** | sungrazer.nrl.navy.mil yine HTTP 000. Üç oturumda dördüncü başarısız deneme → "değerlendirilemez" hükmü geçici aksaklık değil | Rota kapalı sayılabilir; tekrar denemenin getirisi düşük |
| 29 | p4 yerleştirme | **düzeltildi** | "Status: triage built, vetting never run" eklendi: 700 sıralama var, SIMBAD/VSX eşleştirmesi yapılmamış, ve hedefi olan VSX gönderimi ölçümle geçersiz (sibling repoya atıfla). Özgün plan "as originally planned" diye korundu | Düzeltildi, push edildi |
| 30 | p5 yerleştirme | **düzeltildi** | "Status: detector validated, real-data scan returned nothing" eklendi: AUC 0.998 sentetik, gerçek tarama **sıfır aday**; ve bunun null sonuç mu yarım koşu mu olduğunun **belirlenemediği** açıkça yazıldı (taranan sektörler ve eşik kayıtlı değil) | Düzeltildi, push edildi |

## Denetimin sonucu

30 kalem denetlendi. Dağılım: **14 FAYDALI**, **8 SONUÇSUZ**, **3 KUSUR (üçü de düzeltildi)**,
**4 ARAŞTIRMA DEĞİL**, 2 sayı doğrulaması, 1 temiz çıkan şüphe (rapor).

**Tek bir örüntü bütün kusurları açıklıyor:** iş yapılıyor, sonucu okunacak yere yazılmıyor.
T2 bitmişti ama README'sinde sonuç bölümü yoktu; p4'ün 700 sıralaması vardı ama vetting
yapılmadığı yazılmamıştı; p5'in taraması sıfır dönmüştü ve bu hiçbir yerde geçmiyordu. Üçü de
yanlış beyan değil, **eksik kayıt**. "Çıktı yok gibi" hissinin kaynağı buydu — çıktı vardı,
görünmüyordu.

Raporlar bu kusurdan muaf çıktı: hem 33 sayfalık space-ml-lab raporu hem 11 sayfalık archival
raporu iddialarını doğru sınırlıyor.

## Son güncelleme

2026-08-10, tur 3 — denetim tamamlandı

## (kapandı) Tur 3 listesi

- Private araştırma repoları: `opg-lab`, `depth-realtime` — araştırma mı ürün mü.
  `science-cold-cases` private kalacak, yalnızca sınıflandırılacak.
- Yerleştirme eylemleri: p4'ün README hedefi (VSX gönderimi) ölçümle geçersiz, güncellenmeli;
  p5'e "gerçek veri taraması sıfır aday verdi" cümlesi eklenmeli.

## (kapandı) Tur 2 listesi

- `archival-discovery-search` içi: dört rota + iki alt-uç tek tek (çoğu bu oturumda
  doğrulandı, yine de tabloya girsin)
- `cms-dimuon-spectrum` ve `particlenet-jet-tagging` sayılarının repo içinde doğrulanması
- Private araştırma repoları: `science-cold-cases` (private kalacak), `opg-lab`,
  `depth-realtime` — araştırma mı ürün mü, yerleri neresi
- `space-ml-lab` raporunun (33 s.) p4/p5 hakkında ne iddia ettiği — rapor sonuçsuz işleri
  sonuçlanmış gibi mi anlatıyor?

## Son güncelleme

2026-08-10, tur 3
