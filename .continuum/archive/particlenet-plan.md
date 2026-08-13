# Hedef

`particlenet-jet-tagging`'in merkezî iddiası ölçülmüş bir sonuca dönüşmüş olacak: graf yapısı
eşit parametre bütçesinde işe yarıyor mu, ve tohum gürültüsü etkiden küçük mü? Şu anki hâli
tek tohumluk, kapasitesi eşitlenmemiş, ve v1→v2 arasında işareti dönen bir karşılaştırma.
Sonuç ne çıkarsa çıksın gösterilebilir bir artefakt bırakır.

# Doğrulanmış kusur (bu işin sebebi)

Kendi dosyalarından okundu, workflow iddiası değil:
- `SEED = 0` ikisinde de → tohum varyansı hiç ölçülmemiş
- LR 1e-3 sabit, scheduler yok, 15 epoch
- v1→v2 arasında AYNI ANDA üç değişiklik: 20k→30k jet, 3→5 öznitelik, statik→dinamik kNN
- Parametre sayısı hiç raporlanmamış; v2'de ParticleNet ~2 kat kapasiteyle yarışıyor
- **İşaret dönüyor:** v1'de GNN +0.0117 kazanıyor, v2'de 0.0082 kaybediyor

# Görevler

- [x] 0. Profil README'sindeki fazla kuvvetli iddiayı düzelt (yapıldı, push edildi).
- [ ] 1. **Literatür kontrolü (önce bu).** Workflow'un "yayımlanmış tabloda boş hücre"
      gerekçesi hls4ml veri kümesinden gelen sayılara dayanıyor, repo ise JetNet kullanıyor —
      farklı benchmark. JetNet 5-sınıf N=30 için gerçekten yayımlanmış sayılar neler?
      (JEDI-net izleyicileri, SAL-T arXiv:2510.23641, jBOT arXiv:2601.11719, Odagiu
      arXiv:2402.01876, JetFormer arXiv:2601.17215.) Çıktı: repo README'sindeki "~%90+"
      ifadesi doğru benchmark'a bağlanmış ya da düzeltilmiş olacak.
- [ ] 2. Veri: tam JetNet-30 (Zenodo 6975118, ~436 MB, ~880k jet), tek seferde yoğun float32
      dizilere ön-işlenip memory-map edilecek. Jet başına PyG nesnesi ASLA kurulmayacak.
- [ ] 3. Üç model, hepsi yoğun ve MPS-güvenli (torch_cluster/knn_graph YOK — ortamda zaten
      import edilemiyor): Deep Sets, 2 katmanlı Transformer encoder, düz MLP. Üçü de
      **100k ± %5 parametreye** eşitlenecek ve sayı tahmin değil `numel` ile basılacak.
- [ ] 4. Gece-1 pilotu (~3 saat, 200k jet): LR taraması {3e-4, 1e-3, 3e-3}, gerçek throughput
      ölçümü. KILL-3 buradan karara bağlanır.
- [ ] 5. Ana koşu: 3 mimari × 2 öznitelik kolu (ham-3 / mühendislik-5) × 5 tohum.
- [ ] 6. Rapor + repo README düzeltmesi; manşet tek tohumluk fark değil, 5 tohumluk ölçüm olur.

# Bitti sayılma ölçütü

`outputs/` altında her hücre için 5 tohumluk ortalama ± std, parametre sayıları basılı, ve
sınıf başına arka plan reddi (1/eps_B, eps_S = %50 ve %30). README'nin manşeti bu tablodan
okunuyor.

# Kill kriterleri (sayılar görülmeden sabitlendi)

- **KILL-1 (boru hattı geçerliliği):** iç tutarlılık testi — aynı kod, aynı veri, aynı bütçe.
  Deep Sets ham-3 kolunda mevcut v2 sonucunu (%70.5) tam veriyle geçemezse, boru hattı
  bozuktur; hiçbir mimari sonucu raporlanmaz. (Yayımlanmış %75.9 rakamı KILL ölçütü olarak
  KULLANILMAZ — o hls4ml'den, farklı benchmark.)
- **KILL-2 (çözünürlük):** herhangi bir mimaride 5 tohumluk std > 1.0 puan ise, 1 puanlık
  mimari etkisi bu tohum sayısıyla çözülemez. Dur; ya 15 tohuma çık ya doğruluğu bırakıp
  yalnızca bootstrap aralıklı arka plan reddi raporla.
- **KILL-3 (compute):** pilotta tek Transformer tohumu 60 epoch'ta 3 saati aşacaksa, ana
  koşudan ÖNCE 3 tohuma in ve mühendislik-5 kolunu düşür.

# Sınırlar

- Kaggle tercih edilir (API'si var, otomatize edilebilir); Colab Pro yedek. Kaggle token'ı
  Enes'ten gereken TEK manuel adım.
- `torch_cluster` / `knn_graph` kullanılmayacak — ortamda import edilemiyor ve Metal kernel'i
  yok. EdgeConv/ParticleNet ancak yoğun yeniden yazımla ve yalnızca stretch hedefi olarak.
- Commit mesajlarına AI atıfı eklenmez.
- Kriterler sayılar görülmeden sabitlenir; hatalar silinmez, kaydedilir.
- Kapasite eşitlenmeden hiçbir mimari karşılaştırması raporlanmaz — bu işin var oluş sebebi.
