# Inertia Quant 5.2

**Parayla ilgili duyduğun şey doğru mu? Yapıştır, öğren.**

Cevabı gerçek fiyatlar ve resmî enflasyon verir, yapay zekâ değil.
Türkçe, İngilizce, Almanca, İspanyolca, Fransızca, Portekizce, Arapça · 28 ülke.

## 5.2 ile gelenler

- **Tek cümlelik ana sayfa:** açılışta tek kutu var; diğer araçlar altında kapalı durur ve menüden de açılır.
- **Maaş iddiası:** "Maaşım 2 yılda %60 arttı" ya da "geçen yıl 40 bin alıyordum, şimdi 60 bin". Maaş tutarı cihazdan çıkmaz, sunucuya yalnızca zammın oranı gider. Eurostat dışındaki ülkelerde (ABD dahil) enflasyon yıllıktır ve son dönem tahminle tamamlanır.
- **Telegram botu:** iddia sohbet içinde sınanır, gruplarda da çalışır. Kurulumu aşağıda.
- **Kaynak Karnesi:** tavsiyeyi kimin verdiğini yaz, süresi dolunca kaçı tuttu gör. Kaynak adları cihazda kalır.
- **Kullanım sayacı:** kişisel veri tutmadan günlük toplamlar, `/stats` sayfasında.

### Telegram botunu aç

1. Telegram'da **@BotFather**'a yaz: `/newbot`. Bota bir ad ver, sana bir token gönderir.
2. Tokeni sunucunun **Variables** bölümüne `TELEGRAM_BOT_TOKEN` adıyla ekle. Token şifredir: GitHub'a koyma, kimseye gönderme.
3. Sunucu yeniden başlayınca bağlantıyı kendisi kurar. `/api/health` içinde `"telegram":"botunun_adı"` görünür, ana sayfada "Telegram'da sor" düğmesi çıkar.

Tokeni tek bir sunucuya ekle; iki sunucuda olursa bot son açılana bağlanır. Sunucu uyuyorsa ilk yanıt gecikir. Mesajlar saklanmaz; cümle anlaşılmazsa veya görsel gelirse Google'ın dil modeline sorulur.

### Kullanım sayısını gör

**Variables** bölümüne `STATS_KEY` adıyla uzun ve rastgele bir metin ekle, sonra `https://adresin/stats` sayfasını açıp aynı metni yaz. Ad, IP adresi veya çerez tutulmaz; "Ziyaret" bir cihazın o gün siteyi açmasıdır.

## 5.1 ile gelenler

- **İddia linkleri ve arşiv:** her iddianın kendi sayfası (`/c/...`), link önizleme görseli ve herkese açık arşivi (`/claims`) var. Yazılan cümle yayımlanmaz, yalnızca ölçülen iddia görünür.
- **Ekran görüntüsünden iddia okuma:** görüntü Google'ın dil modeline gönderilir, sunucuda saklanmaz. `GOOGLE_API_KEY` ister. Telefona yüklenmiş sitede Android'in paylaş menüsünden de gelir.
- **Bildirimler:** kararın süresi dolunca, yeni günün grafiğinde, takip edilen ABD şirketi yeni yıllık rapor verince.
- **Meydan okuma ve öğretmen modu:** aynı gizli grafiği arkadaşınla ya da sınıfınla oyna. Sınıflar 30 gün sonra silinir.
- **Vergi ve masraf sonrası gerçek kazanç:** hazır oranlar Türkiye için, Aralık 2026'da kontrol edildi (`v51` bölümünde `TAX_TR`). Oranlar değişince elle güncellenmeli.

Bildirimler sunucu uyanıkken gönderilir. Ücretsiz planda sunucu uyuyorsa geç gelir; tam saatinde gelsin istersen `CRON_KEY` tanımla ve bir zamanlayıcıdan `/api/cron/alerts` adresini çağır.
Kendi alan adını kullanıyorsan `PUBLIC_URL=https://adresin` ekle; linkler o adresle oluşur.

## 5.0 ile gelenler

- **İddia Denetçisi:** "THYAO 3 yılda 5 kat kazandırdı" gibi bir cümleyi gerçek fiyatlarla sınar. Sonucu fiyatlar verir, yapay zekâ değil.
- **Günün Grafiği:** herkese aynı gün aynı gizli grafik, 12 karar.
- **Karar Karnesi:** aldığın kararı ve nedenini yaz, süresi dolunca hiçbir şey yapmamakla karşılaştırılır. Notlar cihazda kalır.
- **Kendi enflasyonum:** harcama kalemlerine göre. Resmî kaynak Eurostat; Türkiye ve Avrupa ülkelerini kapsar, diğer ülkelerde oranı sen yazarsın.
- **Sinyal Karnesi:** sitenin kendi sinyallerinin geçmişi ve değiştirilmeyen canlı kaydı.
- **Rapor karşılaştırma:** iki yılın risk bölümünde ne eklendi, ne çıkarıldı.
- **PDF raporu açma:** KAP'tan veya başka yerden indirdiğin raporu aç, alıntılı yanıt al. KAP'a doğrudan bağlanmaz; canlı KAP verisi Borsa İstanbul ile sözleşme ister. Metin sunucuda en çok 24 saat durur.
- **Paylaşım görseli** ve **Python istemcisi**.

Sinyal kaydı yalnızca sunucu uyanıkken yazılır; uyuduğu günler kayıtta olmaz.

## Python'dan kullan

```
curl -O https://siten/inertia_client.py
pip install httpx pandas
```

```python
from inertia_client import Inertia
iq = Inertia("https://siten", region="TR")
iq.check_claim("NVDA 5 yılda 10 kat kazandırdı")["verdict"]
iq.prices("THYAO.IS", period="5y").pct_change().std()
```

## Bilgisayarında çalıştır

```
cd D:\inertia-quant
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
uvicorn server:app --port 8000
```

Tarayıcıda http://localhost:8000 aç. `.env` içindeki her ayar isteğe bağlıdır.

## Railway'e yükle (ücretsiz, kart istemez)

1. Bu klasörün içindekilerin tamamını GitHub deposuna yükle. `.env` dosyanı yükleme.
2. railway.com'da GitHub ile giriş yap, yeni proje aç, bu depoyu seç. `Dockerfile` kendiliğinden kullanılır.
3. Servise bir **Volume** ekle, bağlama yolu `/data` olsun.
4. **Variables** bölümüne `DATA_DIR=/data`, `GOOGLE_API_KEY` ve `SEC_CONTACT_EMAIL` ekle.
5. **Settings > Networking** altında **Generate Domain** de.
6. `https://adresin/api/health` içinde `"version":"5.2.0"` yazmalı.

Volume takılıysa alarmlar ve eşitleme yedekleri yeniden başlatmada silinmez, `DATABASE_URL` gerekmez.

## Render'a yükle

1. Eski dosyaların yedeğini al, bu klasörün **tamamını** depona kopyala ve gönder. `engine/`, `rag_engine/` ve `lang/` klasörleri eksikse sunucu açılmaz (`No module named 'engine'`).
2. Start command: `uvicorn server:app --host 0.0.0.0 --port $PORT`
3. Environment bölümüne ekle:

| Ad | Ne işe yarar | Yoksa ne olur |
|---|---|---|
| `SEC_CONTACT_EMAIL` | SEC'in istediği gerçek iletişim adresi | SEC istekleri reddedebilir |
| `GOOGLE_API_KEY` | Raporlardan yazılı yanıt, soruları daha iyi anlama | İlgili rapor bölümleri aynen gösterilir |
| `DATABASE_URL` | Alarm ve eşitleme verisi için PostgreSQL | Diski silinen sunucularda bu veriler kaybolur |
| `TELEGRAM_BOT_TOKEN` | Telegram botu | Bot kapalı kalır |
| `STATS_KEY` | `/stats` sayfasının anahtarı | Sayfa sayı göstermez |
| `CRON_KEY` | Sunucu uyurken alarmların çalışması | Alarmlar yalnızca sunucu uyanıkken çalışır |

4. Sunucu uyurken de alarm istiyorsan `CRON_KEY` tanımla ve bir zamanlayıcıdan `/api/cron/alerts` adresini `X-Cron-Key` başlığıyla çağır. Railway'de gerekmez: bekleyen alarm varken sunucu fiyat sorduğu için uyanık kalır.
5. `https://siten/api/health` adresine bak. `"version":"5.2.0"` görmelisin; görmüyorsan hâlâ eski sürüm çalışıyordur.

Render'ın ücretsiz planında sunucu 15 dakika boş kalınca uyur ve diski silinir.

## Kalıcı veri (Neon ile, ücretsiz)

1. neon.com'da bir proje aç. Render sunucunun bölgesine en yakın bölgeyi seç.
2. **Connect** penceresinden `postgresql://` ile başlayan adresi kopyala.
3. Render'da servisinin **Environment** bölümüne `DATABASE_URL` adıyla ekle ve kaydet. Tablolar kendiliğinden oluşur.
4. `/api/health` içinde `"storage":"postgres"` yazmalı. `sqlite` yazıyorsa ayar okunmamış, `unavailable` yazıyorsa adres yanlıştır.

Bu adres şifre içerir: GitHub'a koyma, kimseye gönderme. Supabase kullanacaksan **Session pooler** adresini al; doğrudan adresi Render'dan açılmaz.
Yedek: `pg_dump "ADRES" > yedek.sql`

Sayfa kendisini sunan sunucuyla konuşur. API başka bir adresteyse `index.html` içine `<meta name="api-base" content="https://adres">` ekle.

## Yeni dil ekle

`lang/es.json` dosyasını kopyala (örneğin `lang/it.json`), sağ taraftaki metinleri çevir, `index.html` içindeki `LANGS` listesine `it: "Italiano"` ekle. Çevrilmeyen metin İngilizce görünür.

## Testler ve benchmark

```
pip install -r requirements-dev.txt
py -m pytest tests
py -m rag_engine.evaluator
```

Testler ağ kullanmaz. Benchmark gerçek modeli ölçer ve `GOOGLE_API_KEY` ister.

## Dosyalar

- `server.py` API ve sayfa sunumu
- `engine/data.py` fiyat, kur, enflasyon, ülkeler · `engine/quant.py` hesaplar · `engine/alerts.py` alarmlar · `engine/store.py` kayıt
- `engine/claims.py` iddia · `engine/daily.py` oyun · `engine/decisions.py` karar karnesi · `engine/track.py` sinyal kaydı
- `engine/pages.py` iddia sayfaları, arşiv, önizleme · `engine/reminders.py` bildirimler · `engine/classroom.py` öğretmen modu · `engine/telegram.py` bot · `engine/usage.py` sayaç · `engine/i18n.py` sunucunun yazdığı metinler
- `fonts/` önizleme görselinin yazı tipleri (SIL Open Font License)
- `clients/inertia_client.py` Python istemcisi
- `rag_engine/` SEC raporlarını indirme, bölme, arama, yanıtlama, denetleme
- `index.html`, `lang/`, `sw.js` arayüz
- `app.py` eski Streamlit ekranı; yeni motora bağlandı, ayrıca `pip install streamlit plotly` ister
