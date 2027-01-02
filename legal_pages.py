"""Server-rendered SEO & Google AdSense compliant Legal, Trust & Methodology pages for ICTUS Football."""

from __future__ import annotations

import html
import os

SITE_NAME = "ICTUS Football"
CONTACT_EMAIL = "bthnson@gmail.com"
LEGAL_DOC_VERSION = "v3.0"
LEGAL_DOC_DATE = "02.01.2027"
LEGAL_OWNER_NAME = os.environ.get("LEGAL_OWNER_NAME", "Batuhan Özdemir (ICTUS Football Veri Sorumlusu)").strip()
LEGAL_OWNER_ADDRESS = os.environ.get("LEGAL_OWNER_ADDRESS", "Türkiye (Resmi tebligat adresi talebi için e-posta üzerinden iletilir)").strip()


def _page_shell(
    slug: str,
    title: str,
    description: str,
    eyebrow: str,
    h1: str,
    lead: str,
    body_html: str,
    base_url: str,
) -> bytes:
    canon = f"{base_url.rstrip('/')}{slug}"
    esc_title = html.escape(title)
    esc_desc = html.escape(description)
    esc_h1 = html.escape(h1)
    esc_lead = html.escape(lead)
    esc_eye = html.escape(eyebrow)
    doc_meta_date = f"{LEGAL_DOC_VERSION} · {LEGAL_DOC_DATE}"

    def _nav_cls(p: str) -> str:
        return "nav-a active" if p == slug else "nav-a"

    doc = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{esc_title} · {SITE_NAME}</title>
<meta name="description" content="{esc_desc}" />
<meta name="robots" content="index, follow" />
<link rel="canonical" href="{html.escape(canon)}" />
<meta property="og:type" content="article" />
<meta property="og:title" content="{esc_title} · {SITE_NAME}" />
<meta property="og:description" content="{esc_desc}" />
<meta property="og:url" content="{html.escape(canon)}" />
<link rel="icon" type="image/svg+xml" href="/favicon.svg" />
<link rel="icon" type="image/png" sizes="32x32" href="/favicon-32.png" />
<link rel="apple-touch-icon" sizes="180x180" href="/apple-touch-icon.png" />
<meta name="theme-color" content="#14201B" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@400;600;700&display=swap" rel="stylesheet" />
<style>
  :root {{
    --bg: #F3F5F4; --surface: #FFFFFF; --subtle: #F7F9F8;
    --ink: #14201B; --muted: #5C6862; --line: #DDE3E0; --line-strong: #BFC9C4;
    --home: #1D4ED8; --good: #15803D; --good-tint: #ECFDF3;
    --warn: #A16207; --warn-tint: #FEF9E7;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Archivo', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background: var(--bg); color: var(--ink); line-height: 1.65;
    min-height: 100vh; display: flex; flex-direction: column;
  }}
  a {{ color: var(--home); text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  header {{
    position: sticky; top: 0; z-index: 40;
    background: var(--surface); border-bottom: 1px solid var(--line);
    padding: 0 20px; height: 56px;
    display: flex; align-items: center; justify-content: space-between; gap: 16px;
  }}
  .brand {{
    display: inline-flex; align-items: center; gap: 10px;
    color: var(--ink); font-weight: 700; letter-spacing: 0.14em; font-size: 16px;
    text-decoration: none;
  }}
  .brand:hover {{ text-decoration: none; }}
  .brand-mark {{
    width: 32px; height: 32px; border-radius: 7px;
    background: var(--ink); color: #FFFFFF;
    display: grid; place-items: center; font-size: 13px; font-weight: 700; letter-spacing: 0;
  }}
  nav {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
  .nav-a {{
    padding: 6px 11px; border-radius: 6px; font-size: 13px; font-weight: 600;
    color: var(--muted); text-decoration: none; transition: background .15s, color .15s;
  }}
  .nav-a:hover {{ background: var(--subtle); color: var(--ink); text-decoration: none; }}
  .nav-a.active {{ background: var(--ink); color: #FFFFFF; }}
  main {{
    flex: 1; width: 100%; max-width: 920px; margin: 0 auto;
    padding: 28px 18px 48px;
  }}
  .hero {{
    background: var(--surface); border: 1px solid var(--line); border-radius: 12px;
    padding: 28px; margin-bottom: 20px;
  }}
  .eyebrow {{
    display: inline-block; padding: 3px 10px; border-radius: 99px;
    background: var(--good-tint); border: 1px solid rgba(21,128,61,0.3);
    color: var(--good); font-size: 11.5px; font-weight: 700; letter-spacing: 0.04em;
    margin-bottom: 12px;
  }}
  h1 {{ font-size: 30px; line-height: 1.18; letter-spacing: -0.02em; margin-bottom: 10px; }}
  .lead {{ font-size: 15px; color: var(--muted); max-width: 740px; }}
  .meta-line {{
    margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--line);
    font-size: 12px; color: var(--muted); display: flex; gap: 16px; flex-wrap: wrap;
  }}
  .card {{
    background: var(--surface); border: 1px solid var(--line); border-radius: 12px;
    padding: 24px 28px; margin-bottom: 16px;
  }}
  .card h2 {{
    font-size: 18px; font-weight: 700; margin-bottom: 10px;
    padding-bottom: 8px; border-bottom: 1px solid var(--line);
  }}
  .card h3 {{ font-size: 15px; font-weight: 700; margin: 14px 0 6px; color: var(--ink); }}
  .card p {{ font-size: 14.5px; color: #2A3530; margin-bottom: 10px; }}
  .card p:last-child {{ margin-bottom: 0; }}
  .card ul {{ margin: 8px 0 12px 20px; }}
  .card li {{ font-size: 14.5px; color: #2A3530; margin-bottom: 6px; }}
  .callout {{
    background: var(--warn-tint); border: 1px solid rgba(161,98,7,0.32);
    border-left: 4px solid var(--warn); border-radius: 8px;
    padding: 14px 16px; margin: 14px 0; font-size: 13.5px; color: var(--ink);
  }}
  .callout-ok {{
    background: var(--good-tint); border: 1px solid rgba(21,128,61,0.3);
    border-left: 4px solid var(--good); border-radius: 8px;
    padding: 14px 16px; margin: 14px 0; font-size: 13.5px; color: var(--ink);
  }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 12px; margin: 14px 0;
  }}
  .kpi {{
    background: var(--subtle); border: 1px solid var(--line); border-radius: 8px;
    padding: 14px;
  }}
  .kpi b {{ display: block; font-size: 22px; color: var(--ink); line-height: 1.2; }}
  .kpi span {{ font-size: 12px; color: var(--muted); }}
  .contact-box {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 14px; margin-top: 12px;
  }}
  .c-item {{
    background: var(--subtle); border: 1px solid var(--line); border-radius: 8px;
    padding: 16px;
  }}
  .c-item small {{ display: block; font-size: 11px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 4px; }}
  .c-item strong {{ font-size: 15px; color: var(--ink); }}
  .c-item p {{ font-size: 13px; color: var(--muted); margin-top: 6px; }}
  footer {{
    border-top: 1px solid var(--line); background: var(--surface);
    padding: 16px 20px; font-size: 12.5px; color: var(--muted);
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  }}
  .ft-links {{ display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }}
  .ft-links a {{ color: var(--ink); font-weight: 600; }}
  @media (max-width: 680px) {{
    header {{ height: auto; padding: 10px 14px; flex-direction: column; align-items: flex-start; }}
    .hero, .card {{ padding: 18px; }}
    h1 {{ font-size: 24px; }}
  }}
</style>
</head>
<body>
<header>
  <a class="brand" href="/">
    <span class="brand-mark">IF</span>
    <span>ICTUS FOOTBALL</span>
  </a>
  <nav aria-label="Sayfa gezintisi">
    <a class="nav-a" href="/">Ana Sayfa</a>
    <a class="nav-a" href="/haftanin-maclari">Haftanın Maçları</a>
    <a class="nav-a" href="/canli">Canlı Maç</a>
    <a class="{_nav_cls('/hakkimizda')}" href="/hakkimizda">Hakkımızda</a>
    <a class="{_nav_cls('/gizlilik-politikasi')}" href="/gizlilik-politikasi">Gizlilik &amp; KVKK</a>
    <a class="{_nav_cls('/kullanim-kosullari')}" href="/kullanim-kosullari">Kullanım Koşulları</a>
    <a class="{_nav_cls('/iletisim')}" href="/iletisim">İletişim</a>
  </nav>
</header>
<main>
  <section class="hero">
    <span class="eyebrow">{esc_eye}</span>
    <h1>{esc_h1}</h1>
    <p class="lead">{esc_lead}</p>
    <div class="meta-line">
      <span>Platform: {SITE_NAME}</span>
      <span>Sürüm / Güncelleme: {doc_meta_date}</span>
      <span>Kapsam: Bağımsız Spor Veri Bilimi &amp; Eğlence Amaçlı Analiz</span>
    </div>
  </section>
  {body_html}
</main>
<footer>
  <span>ICTUS Football, futbol veri bilimi ve eğlence amaçlı istatistiksel simülasyon platformudur. Bahis veya şans oyunu hizmeti sunmaz.</span>
  <div class="ft-links">
    <a href="/hakkimizda">Hakkımızda</a>
    <a href="/gizlilik-politikasi">Gizlilik Politikası</a>
    <a href="/kullanim-kosullari">Kullanım Koşulları</a>
    <a href="/iletisim">İletişim</a>
  </div>
</footer>
</body>
</html>"""
    return doc.encode("utf-8")


def render_legal_page(norm_path: str, base_url: str) -> bytes | None:
    p = norm_path.rstrip("/") or "/"
    if p in ("/hakkimizda", "/about"):
        data_src_note = (
            "Fikstür, skor ve maç istatistikleri <strong>API-Football (API-Sports)</strong> hizmetinden kullanım şartları çerçevesinde alınmaktadır. "
            if os.environ.get("APIFOOTBALL_KEY", "").strip()
            else ""
        )
        body = f"""
  <article class="card">
    <h2>Misyonumuz: Futbolu Veri ve Matematikle Okumak</h2>
    <p><strong>ICTUS Football</strong>, futbolseverler, spor analistleri ve veri bilimi meraklıları için geliştirilmiş bağımsız bir <strong>futbol istatistiği, beklenen gol (xG) analizi ve eğlence amaçlı maç simülasyon platformudur</strong>. Amacımız; maçları yalnızca puan tablosu veya son 5 maç skoru gibi yüzeysel verilerle değil, takımların gerçek oyun üstünlüğü, taktik formasyonları ve olasılık matematiği üzerinden anlaşılır görsellerle incelemektir.</p>
    <div class="callout-ok">
      <strong>Net Konumlandırma:</strong> ICTUS Football bir bahis sitesi, şans oyunu operatörü veya bahis danışmanlığı hizmeti değildir. Sitede yer alan tüm yapay zeka skor simülasyonları ve olasılık dağılımları yalnızca <strong>eğlence, bilgilendirme ve istatistiksel araştırma</strong> amacıyla üretilir; gerçek müsabaka sonuçlarını garanti etmez.
    </div>
    <div class="kpi-grid">
      <div class="kpi"><b>10 Lig</b><span>Türkiye, İngiltere, İspanya, İtalya, Almanya, Fransa, Hollanda, Portekiz, Belçika</span></div>
      <div class="kpi"><b>5.600+ Maç</b><span>Sıfır veri sızıntılı geriye dönük kör doğrulama (backtest)</span></div>
      <div class="kpi"><b>2D Stadyum</b><span>5 dakikalık maç akışı ve kademe görselleştirmesi</span></div>
      <div class="kpi"><b>%100 Bağımsız</b><span>Bahis bağlantısı yok, sponsorlu yönlendirme yok</span></div>
    </div>
  </article>

  <article class="card">
    <h2>İstatistiksel Modelleme Metodolojimiz (U4b Motoru)</h2>
    <p>Platformdaki analizler, akademik spor analitiği literatüründe yaygın olarak kullanılan istatistiksel bileşenlerin bir araya getirilmesiyle oluşturulan açık ve ölçülebilir bir simülasyon hattıyla hesaplanır:</p>
    <ul>
      <li><strong>Beklenen Gol (xG) ve Hücum/Savunma Gücü:</strong> Takımların yalnızca attığı/yediği goller değil; şut kalitesi, isabetli şut yoğunluğu, korner baskısı ve topla oynama verileri zamana göre ağırlıklandırılarak gerçek hücum ve savunma gücü ölçülür.</li>
      <li><strong>Çift Yönlü Lig Güç Grafiği (PageRank &amp; Elo):</strong> Lig içi rakiplerin zorluk derecesi bir ağ modeliyle çözümlenir; güçlü rakiplere karşı deplasmanda alınan performanslar daha yüksek ağırlık taşır.</li>
      <li><strong>6 Fazlı Hibrit Dixon-Coles &amp; Markov Akışı:</strong> Bir maçta ilk golün ardından oyunun açılma eğilimi, kontra atak fazları ve 0-0 kilitlenme riski (Bayesian 0-0 Bağlam Ağı) gerçek maç dakika olaylarına göre kalibre edilir.</li>
      <li><strong>Kadro ve Taktik Katmanı:</strong> Açıklanan sakatlık, cezalı oyuncu, yoğun fikstür dinlenme süresi (dinlenme günü) ve kaleci kurtarış verileri her karşılaşma için modele yansıtılır.</li>
      <li><strong>Dinamik Lig Güven Eşikleri:</strong> Her ligin kendi istatistiksel karakterine göre geriye dönük kör testlerle kalibre edilen 3 kademeli (Eşik Üstü, Güçlü Sinyal, Yüksek Olasılık) dinamik olasılık eşiği uygulanır; sürpriz olasılık kaymaları ayrıca işaretlenir.</li>
      <li><strong>2D Stadyum, Canlı Nabız &amp; Maç Lobisi:</strong> Her karşılaşmanın 5 dakikalık tahmini gol temposu, taktik dizilişi, kırmızı kart etkili canlı olasılık nabzı ve otomatik filtreli topluluk lobisi sunulur.</li>
    </ul>
  </article>

  <article class="card">
    <h2>Kapsanan Ligler ve Şeffaflık</h2>
    <p>ICTUS Football halihazırda Avrupa ve Türkiye ekseninde 10 büyük futbol ligini düzenli olarak takip eder: <strong>Süper Lig (Türkiye)</strong>, <strong>Premier League ve Championship (İngiltere)</strong>, <strong>La Liga (İspanya)</strong>, <strong>Serie A (İtalya)</strong>, <strong>Bundesliga (Almanya)</strong>, <strong>Ligue 1 (Fransa)</strong>, <strong>Eredivisie (Hollanda)</strong>, <strong>Liga Portugal (Portekiz)</strong> ve <strong>Pro League (Belçika)</strong>.</p>
    <p>Hiçbir lig, kulüp, federasyon veya ticari kuruluşla resmi ortaklığımız yoktur. Telifli kulüp armaları veya lig logoları yerine kendi özgün geometrik ikonlarımız kullanılır. {data_src_note}xG, güç puanları ve olasılık dağılımları ICTUS Football'un kendi modeliyle hesaplanan tahminlerdir; resmi federasyon verisi değildir.</p>
  </article>
"""
        return _page_shell(
            "/hakkimizda",
            "Hakkımızda ve Metodoloji",
            "ICTUS Football bağımsız futbol veri bilimi, xG analizi ve eğlence amaçlı istatistiksel maç simülasyonu platformu hakkında bilgi ve metodoloji.",
            "HAKKIMIZDA & METODOLOJİ",
            "ICTUS Football Nedir?",
            "Futbolu sezgilerle değil veri bilimi, beklenen gol (xG) ve olasılık matematiğiyle inceleyen bağımsız spor analitiği ve eğlence platformu.",
            body,
            base_url,
        )

    if p in ("/gizlilik-politikasi", "/privacy"):
        body = f"""
  <article class="card">
    <h2>1. Genel Çerçeve ve Veri Sorumlusu Kimliği (KVKK m. 10 &amp; 5651 m. 3)</h2>
    <p><strong>ICTUS Football</strong> olarak ziyaretçilerimizin ve üyelerimizin kişisel verilerinin korunmasına önem veriyoruz. Bu Aydınlatma Metni ile Gizlilik ve Çerez Politikası; <strong>6698 sayılı Kişisel Verilerin Korunması Kanunu (KVKK)</strong>, Avrupa Birliği <strong>Genel Veri Koruma Tüzüğü (GDPR)</strong> ve <strong>Google Yayıncı / AdSense Politikaları</strong> çerçevesinde hazırlanmıştır (Sürüm: <strong>{LEGAL_DOC_VERSION}</strong>, Yürürlük: <strong>{LEGAL_DOC_DATE}</strong>).</p>
    <ul>
      <li><strong>Veri Sorumlusu / İçerik Sağlayıcı:</strong> {html.escape(LEGAL_OWNER_NAME)}</li>
      <li><strong>Resmi İletişim &amp; KVKK Başvuru E-Postası:</strong> <a href="mailto:{CONTACT_EMAIL}">{CONTACT_EMAIL}</a></li>
      <li><strong>Tebligat / Yerleşim Bilgisi:</strong> {html.escape(LEGAL_OWNER_ADDRESS)}</li>
      <li><strong>Barındırma (Hosting) Altyapısı:</strong> Render Services Inc. (Bulut Sunucu Altyapısı)</li>
    </ul>
  </article>

  <article class="card">
    <h2>2. Google AdSense, Reklam Teknolojileri ve Rıza Yönetimi</h2>
    <p>Platformumuzun ücretsiz yayın hayatını sürdürebilmesi için <strong>Google AdSense</strong> ve iş ortağı reklam teknolojileri kullanılabilir. <strong>Türkiye dahil tüm ziyaretçiler</strong> için zorunlu olmayan analitik ve reklam çerezleri, yalnızca sayfa altındaki <strong>Çerez Tercih Çubuğu</strong> üzerinden açık onay verilmesi halinde etkinleştirilir:</p>
    <ul>
      <li><strong>Google dahil üçüncü taraf reklam tedarikçileri</strong>, onayınız doğrultusunda bu web sitesine veya diğer web sitelerine yapılan ziyaretlere dayalı reklam sunmak amacıyla çerezler (cookies) kullanabilir.</li>
      <li><strong>Tercih Değiştirme:</strong> Sayfa altındaki <strong>Çerez Ayarları</strong> bağlantısından onayınızı dilediğiniz zaman tek tıkla geri alabilir veya yalnızca zorunlu çerezleri seçebilirsiniz.</li>
      <li><strong>Kişiselleştirilmiş Reklamları Kapatma (Opt-Out):</strong> Kullanıcılar diledikleri zaman <a href="https://myadcenter.google.com/" target="_blank" rel="noopener noreferrer">Google Reklam Ayarları (My Ad Center)</a> veya <a href="https://www.aboutads.info/choices/" target="_blank" rel="noopener noreferrer">www.aboutads.info</a> üzerinden kişiselleştirilmiş reklamları kapatabilirler.</li>
      <li><strong>Avrupa Ekonomik Alanı (AEA) ve Birleşik Krallık Kullanıcıları:</strong> AEA ve Birleşik Krallık'tan bağlanan ziyaretçiler için Google sertifikalı Rıza Yönetim Platformu (CMP) standartlarına uygun rıza sinyalleri (Consent Mode v2) uygulanır.</li>
    </ul>
  </article>

  <article class="card">
    <h2>3. İşlenen Kişisel Veriler, Toplama Yöntemi ve Hukuki Sebepler (KVKK m. 5 &amp; m. 10)</h2>
    <p>Sitemizdeki genel maç analizleri, haftalık 10 lig fikstürü, 2D stadyum görselleri ve canlı maç nabzı <strong>üyelik veya form doldurmadan</strong> incelenebilir. Üye olmayan ziyaretçilerde yalnızca web sunucusunun teknik güvenliği, DDoS koruması ve bağlantı sürekliliği amacıyla geçici sunucu erişim kayıtları (IP adresi ve HTTP başlıkları) işlenir; zorunlu olmayan çerezler açık onay olmadan çalıştırılmaz.</p>
    <p><strong>Toplama Yöntemi:</strong> Kişisel verileriniz; web tarayıcınız üzerinden Google OAuth kimlik doğrulama akışı, üyelik tamamlama formu, Maç Lobisi mesaj alanı ve çerez tercih çubuğu aracılığıyla elektronik ortamda kısmen veya tamamen otomatik yollarla toplanmaktadır.</p>
    <ul>
      <li><strong>Kimlik ve İletişim Bilgisi (Ad-Soyad, Gmail Adresi, Profil Fotoğrafı URL'si):</strong> Yalnızca üyelik hesabının oluşturulması, oturum güvenliği ve talep yönetimi amacıyla <strong>KVKK m. 5/2-c (sözleşmenin kurulması ve ifası)</strong> ve <strong>m. 5/2-f (güvenlik meşru menfaati)</strong> hukuki sebeplerine dayanılarak işlenir. Gerçek adınız ve e-posta adresiniz diğer ziyaretçilerle kesinlikle paylaşılmaz.</li>
      <li><strong>Kullanıcı Adı (<code>@kullanici_adi</code>) ve Maç Lobisi Yorumları:</strong> Maç Lobisi topluluk özelliğinin sunulması amacıyla <strong>KVKK m. 5/2-c (sözleşmenin ifası)</strong> kapsamında işlenir; yalnızca seçtiğiniz takma adla görüntülenir, otomatik moderasyon filtresinden geçer ve ilgili maç lobisi kapandıktan 48 saat sonra kamuya açık veritabanından otomatik silinir.</li>
      <li><strong>Oturum ve Güvenlik Kayıtları (Oturum Süresi, Cihaz Türü, Sözleşme Sürüm Onay Zamanı):</strong> Sistem güvenliği, kötüye kullanımın önlenmesi ve hukuki ispat yükümlülükleri kapsamında <strong>KVKK m. 5/2-ç (hukuki yükümlülük)</strong> ve <strong>m. 5/2-f (meşru menfaat)</strong> sebepleriyle işlenir.</li>
      <li><strong>Bölgesel Bilgi (Şehir / İlçe · Tamamen İsteğe Bağlı):</strong> Hizmetten yararlanmak için zorunlu değildir; yalnızca kullanıcının kendi özgür iradesiyle doldurması halinde <strong>KVKK m. 5/1 (açık rıza)</strong> kapsamında anonimleştirilmiş toplu istatistikler için işlenir ve dilediğiniz an silebilirsiniz.</li>
    </ul>
    <h3>Yurt Dışına Veri Aktarımı (KVKK Madde 9 Bilgilendirmesi)</h3>
    <p>İsteğe bağlı Google (Gmail) üyeliği kullanıldığında kimlik doğrulama, veritabanı ve uygulama barındırma süreçleri yurt dışında yerleşik bulut işlemcileri (<strong>Supabase Inc. / AWS</strong>, <strong>Google LLC</strong> ve <strong>Render Services Inc.</strong>) aracılığıyla yürütülmektedir. Yurt dışı veri aktarımları, <strong>6698 sayılı KVKK'nın 9. maddesinde</strong> öngörülen uygun güvenceler, standart sözleşme çerçevesi ve teknik veri güvenliği tedbirleri (HTTPS/TLS uçtan uca şifreleme, Satır Düzeyinde Güvenlik - RLS) gözetilerek gerçekleştirilir.</p>
    <h3>Veri Güvenliği ve Yönetici Erişimi (KVKK m. 12)</h3>
    <p>Üyelik verileri <strong>Supabase</strong> altyapısında şifreli iletişim ve <strong>Satır Düzeyinde Güvenlik (RLS)</strong> politikalarıyla korunur. Normal üyeler yalnızca kendi profil ve kayıtlarına erişebilir. Veri sorumlusu, yalnızca teknik destek, suistimal önleme ve kullanıcı taleplerinin karşılanması amacıyla JWT doğrulamalı yönetim panelinden kayıtları görüntüleyebilir. Kişisel verileriniz üçüncü taraflara satılmaz ve izinsiz ticari elektronik ileti (pazarlama e-postası/SMS) gönderilmez.</p>
  </article>

  <article class="card">
    <h2>4. Çerez (Cookie) Türleri ve Kontrolü</h2>
    <ul>
      <li><strong>Zorunlu Teknik Çerezler / Yerel Depolama (Onaya Tabi Değildir):</strong> Dil tercihi (TR/EN), çerez tercih kaydı ve oturum güvenliğinin sağlanması için kullanılır (KVKK m. 5/2-f).</li>
      <li><strong>Analitik ve Performans Çerezleri (Açık Rızaya Tabidir):</strong> Yalnızca Çerez Tercih Çubuğu üzerinden onay vermeniz halinde toplu performans ve hata ölçümü için etkinleşir (KVKK m. 5/1).</li>
      <li><strong>Reklam Çerezleri (Açık Rızaya Tabidir):</strong> Yalnızca Çerez Tercih Çubuğu üzerinden onay vermeniz halinde (Consent Mode v2 sinyaliyle) reklam gösterimi ve sıklık sınırlaması için etkinleşir (KVKK m. 5/1).</li>
    </ul>
    <p>Tercihlerinizi sayfa altındaki <strong>Çerez Ayarları</strong> bağlantısından veya tarayıcınızın gizlilik ayarlarından dilediğiniz zaman değiştirebilirsiniz.</p>
  </article>

  <article class="card">
    <h2>5. KVKK Madde 11 Kapsamındaki Haklarınız ve Başvuru Usulü</h2>
    <p>6698 sayılı KVKK'nın 11. maddesi uyarınca veri sorumlusuna başvurarak aşağıdaki hakların tamamını kullanabilirsiniz:</p>
    <ul>
      <li><strong>(a)</strong> Kişisel verilerinizin işlenip işlenmediğini öğrenme,</li>
      <li><strong>(b)</strong> Kişisel verileriniz işlenmişse buna ilişkin bilgi talep etme,</li>
      <li><strong>(c)</strong> Kişisel verilerinizin işlenme amacını ve bunların amacına uygun kullanılıp kullanılmadığını öğrenme,</li>
      <li><strong>(ç)</strong> Yurt içinde veya yurt dışında kişisel verilerinizin aktarıldığı üçüncü kişileri bilme,</li>
      <li><strong>(d)</strong> Kişisel verilerinizin eksik veya yanlış işlenmiş olması hâlinde bunların düzeltilmesini isteme,</li>
      <li><strong>(e)</strong> KVKK m. 7 şartları çerçevesinde kişisel verilerinizin silinmesini veya yok edilmesini isteme,</li>
      <li><strong>(f)</strong> (d) ve (e) bentleri uyarınca yapılan işlemlerin, kişisel verilerin aktarıldığı üçüncü kişilere bildirilmesini isteme,</li>
      <li><strong>(g)</strong> İşlenen verilerin münhasıran otomatik sistemler vasıtasıyla analiz edilmesi suretiyle aleyhinize bir sonucun ortaya çıkmasına itiraz etme,</li>
      <li><strong>(ğ)</strong> Kişisel verilerinizin kanuna aykırı olarak işlenmesi sebebiyle zarara uğramanız hâlinde zararın giderilmesini talep etme.</li>
    </ul>
    <p><strong>Başvuru Yöntemi ve Süre:</strong> Taleplerinizi kayıtlı e-posta adresinizden <a href="mailto:{CONTACT_EMAIL}">{CONTACT_EMAIL}</a> adresine iletebilirsiniz. Başvurularınız en geç <strong>48 saat içinde teknik incelemeye alınır</strong> ve KVKK m. 13 uyarınca talebin niteliğine göre yasal süre olan <strong>en geç 30 gün içinde</strong> ücretsiz olarak kesin sonuçlandırılır.</p>
  </article>
"""
        return _page_shell(
            "/gizlilik-politikasi",
            "Gizlilik Politikası, Çerez ve KVKK",
            "ICTUS Football gizlilik politikası, 6698 sayılı KVKK aydınlatma metni, GDPR ve Google AdSense çerez bildirimleri.",
            "GİZLİLİK, ÇEREZ & KVKK",
            "Gizlilik Politikası ve KVKK Aydınlatma Metni",
            "Kişisel verilerinizin nasıl korunduğu, çerez tercihleri ve Google AdSense üçüncü taraf reklam bildirimleri hakkında açık bilgilendirme.",
            body,
            base_url,
        )

    if p in ("/kullanim-kosullari", "/terms"):
        body = """
  <article class="card">
    <h2>1. Hizmetin Niteliği: Eğlence ve İstatistiksel Veri Analizi</h2>
    <p><strong>ICTUS Football</strong>; futbol müsabakalarına ilişkin istatistiksel veri görselleştirme, beklenen gol (xG) modellemesi, 2D taktik simülasyonu ve olasılık hesaplamaları sunan bağımsız bir <strong>bilgilendirme ve eğlence platformudur</strong>.</p>
    <div class="callout">
      <strong>Önemli Feragatname:</strong> Sitede yer alan yapay zeka skor simülasyonları, maç olasılık yüzdeleri ve canlı maç nabzı çıktıları <strong>yalnızca eğlence, spor veri bilimi ve istatistiksel inceleme</strong> amaçlıdır. Hiçbir içerik bahis tavsiyesi, yatırım/finansal yönlendirme veya kesin sonuç garantisi niteliği taşımaz.
    </div>
  </article>

  <article class="card">
    <h2>2. Bahis ve Şans Oyunları Politikası (7258 &amp; 5651 Sayılı Kanunlar)</h2>
    <ul>
      <li>ICTUS Football bir bahis sitesi, şans oyunu bayisi veya bahis aracısı değildir.</li>
      <li>Site üzerinden gerçek parayla bahis oynatılmaz, kupon kabul edilmez, ödeme veya bakiye işlemi yapılmaz.</li>
      <li>Yasal veya yasa dışı hiçbir bahis operatörüne yönlendirme bağlantısı (affiliate link), promosyon kodu, oran kıyaslaması veya teşvik edici reklam yayınlanmaz.</li>
      <li>Türkiye Cumhuriyeti <strong>7258 sayılı Kanun</strong> uyarınca yetkisiz bahis oynatmak, aracılık etmek veya reklamını yapmak yasaktır; platformumuz bu kurallara mutlak surette riayet eder.</li>
    </ul>
  </article>

  <article class="card">
    <h2>3. İstatistiksel Modellerin Doğası ve Sorumluluk Reddi</h2>
    <p>Tüm olasılık ve skor simülasyonları geçmiş müsabaka verilerine dayanan matematiksel algoritmalarla otomatik olarak üretilir. Futbol; sakatlıklar, kırmızı kartlar, hakem kararları, hava koşulları ve beklenmedik anlık gelişmeler nedeniyle yüksek belirsizlik içeren bir spordur. Geçmiş sezonlardaki geriye dönük test (backtest) sonuçları gelecek maçlar için hiçbir garanti oluşturmaz.</p>
    <p>Kullanıcılar, bu sitedeki istatistiksel bilgileri kullanarak alacakları kişisel kararlardan münhasıran kendileri sorumludur. <strong>Türk Borçlar Kanunu m. 115 uyarınca kanunen sınırlandırılamayan kast ve ağır kusur halleri saklı kalmak kaydıyla</strong>, istatistiksel simülasyon çıktılarının kullanımından doğabilecek doğrudan veya dolaylı zararlardan ICTUS Football sorumlu tutulamaz.</p>
  </article>

  <article class="card">
    <h2>4. Bağımsızlık Beyanı ve Fikri Mülkiyet</h2>
    <p>ICTUS Football'un TFF, Spor Toto Teşkilat Başkanlığı, UEFA, FIFA, Premier League, La Liga, Serie A, Bundesliga, Ligue 1, Eredivisie, Liga Portugal, Belçika Pro League veya herhangi bir spor kulübü ile resmi ortaklığı, temsilciliği ya da sponsorluk ilişkisi bulunmamaktadır. Takım ve lig isimleri yalnızca kamuya açık spor istatistiklerinin tanımlanması amacıyla kullanılır. Site arayüzü, özgün ikonlar, veri görselleştirmeleri ve yazılım kodu ICTUS Football'a aittir.</p>
  </article>

  <article class="card">
    <h2>5. Genel İzleyici Kapsamı ve 18+ Üyelik Koşulları</h2>
    <p>ICTUS Football'da yayımlanan maç istatistikleri, beklenen gol (xG) grafikleri ve 2D saha görselleri genel bilgilendirme ve spor analizi amaçlı erişime açıktır; herhangi bir bahis veya şans oyunu hizmeti içermez. İsteğe bağlı Google (Gmail) üyeliği oluşturmak ve Maç Lobisinde yorum paylaşmak için Türk Medeni Kanunu uyarınca <strong>18 yaşını doldurmuş (reşit)</strong> olmak, Kullanım Koşulları ile Topluluk Kurallarını kabul etmek ve KVKK Aydınlatma Metni'ni incelemek gerekir.</p>
  </article>

  <article class="card">
    <h2>6. Maç Lobisi Topluluk Kuralları ve 5651 Yer Sağlayıcı Bildirimi</h2>
    <p>Maç Lobilerinde kullanıcılar tarafından paylaşılan tüm yorumların hukuki ve cezai sorumluluğu bizzat ilgili içeriği üreten üyeye aittir. ICTUS Football, 5651 sayılı Kanun kapsamında yer sağlayıcı niteliğiyle aşağıdaki önleyici kuralları otomatik olarak uygular:</p>
    <ul>
      <li>Küfür, hakaret, nefret söylemi, harici web bağlantısı, telefon numarası, IBAN ve ticari reklam paylaşımı yasaktır ve sunucu taraflı otomatik filtrelerle engellenir.</li>
      <li>7258 sayılı Kanuna aykırı yasa dışı bahis, kupon satışı, VIP grup veya oran yönlendirmesi paylaşımı kesinlikle yasaktır.</li>
      <li>Topluluk tarafından 3 farklı üyece raporlanan mesajlar otomatik olarak gizlenir; maç lobileri karşılaşma bitiminden 30 dakika sonra kapanır ve mesajlar 48 saat içinde veritabanından otomatik silinir.</li>
      <li>Hukuka aykırı içeriklere ilişkin uyar-kaldır bildirimleri için <a href="/iletisim">İletişim</a> sayfası veya <strong>bthnson@gmail.com</strong> adresi üzerinden ulaşabilirsiniz.</li>
    </ul>
  </article>
"""
        return _page_shell(
            "/kullanim-kosullari",
            "Kullanım Koşulları ve Yasal Uyarı",
            "ICTUS Football kullanım koşulları, eğlence ve istatistiksel analiz feragatnamesi, 7258 sayılı kanun uyumu ve sorumluluk reddi.",
            "KULLANIM KOŞULLARI",
            "Kullanım Koşulları ve Yasal Feragatname",
            "Platformun eğlence ve spor veri bilimi odaklı kullanım esasları, bağımsızlık beyanı ve sorumluluk sınırları.",
            body,
            base_url,
        )

    if p in ("/iletisim", "/contact"):
        body = f"""
  <article class="card">
    <h2>Bize Ulaşın</h2>
    <p>ICTUS Football hakkında teknik geri bildirimleriniz, veri düzeltme önerileriniz, telif/içerik bildirimleriniz, KVKK kapsamında kişisel veri talepleriniz veya kurumsal iş birlikleri için aşağıdaki resmi kanallardan bizimle iletişime geçebilirsiniz.</p>
    <div class="contact-box">
      <div class="c-item">
        <small>Resmi E-Posta</small>
        <strong><a href="mailto:{CONTACT_EMAIL}">{CONTACT_EMAIL}</a></strong>
        <p>Genel iletişim, teknik destek, reklam/sponsorluk ve içerik bildirimleri.</p>
      </div>
      <div class="c-item">
        <small>KVKK &amp; Hesap Silme Talebi</small>
        <strong>Konu: "KVKK / Hesap Silme"</strong>
        <p>Kayıtlı e-posta adresinizden iletilen talepler en geç 48 saat içinde incelemeye alınır ve KVKK m. 13 yasal süresi olan en geç 30 gün içinde sonuçlandırılır.</p>
      </div>
      <div class="c-item">
        <small>Yanıt Süresi &amp; Çalışma Saatleri</small>
        <strong>Hafta içi 09:00 - 18:00 (TRT)</strong>
        <p>Tüm mesajlara ortalama 24-48 iş saati içinde dönüş yapılır.</p>
      </div>
      <div class="c-item">
        <small>5651 m. 3 &amp; KVKK m. 10 Veri Sorumlusu Künyesi</small>
        <strong>{html.escape(LEGAL_OWNER_NAME)}</strong>
        <p>E-Posta: <a href="mailto:{CONTACT_EMAIL}">{CONTACT_EMAIL}</a> · Yerleşim / Tebligat: {html.escape(LEGAL_OWNER_ADDRESS)} · Barındırma (Hosting): Render Services Inc.</p>
      </div>
    </div>
  </article>

  <article class="card">
    <h2>İletişim Kapsamı Hakkında Bilgilendirme</h2>
    <p>ICTUS Football bağımsız bir spor istatistiği ve eğlence amaçlı simülasyon platformudur. E-posta veya diğer kanallar üzerinden özel bahis tahmini, ücretli kupon danışmanlığı, VIP grup üyeliği veya bahis sitesi yönlendirmesi <strong>kesinlikle yapılmamaktadır</strong>; bu yöndeki taleplere yanıt verilmez.</p>
    <p>Yasal düzenlemeler ve gizlilik esasları için <a href="/gizlilik-politikasi">Gizlilik Politikası</a> ve <a href="/kullanim-kosullari">Kullanım Koşulları</a> sayfalarını inceleyebilirsiniz.</p>
  </article>
"""
        return _page_shell(
            "/iletisim",
            "İletişim",
            "ICTUS Football resmi iletişim kanalları, teknik destek, telif bildirimi ve KVKK veri talebi bilgileri.",
            "İLETİŞİM",
            "ICTUS Football İletişim",
            "Teknik destek, veri geri bildirimi, KVKK talepleri ve kurumsal iletişim için bize doğrudan ulaşabilirsiniz.",
            body,
            base_url,
        )

    return None


def build_robots_txt(base_url: str) -> bytes:
    base = base_url.rstrip("/")
    txt = (
        "User-agent: *\n"
        "Allow: /\n"
        "Disallow: /api/\n"
        "Disallow: /admin\n"
        f"\nSitemap: {base}/sitemap.xml\n"
    )
    return txt.encode("utf-8")


def build_sitemap_xml(base_url: str) -> bytes:
    base = base_url.rstrip("/")
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    urls = [
        ("/", "daily", "1.0"),
        ("/haftanin-maclari", "hourly", "0.9"),
        ("/canli", "hourly", "0.9"),
        ("/hakkimizda", "monthly", "0.7"),
        ("/gizlilik-politikasi", "monthly", "0.6"),
        ("/kullanim-kosullari", "monthly", "0.6"),
        ("/iletisim", "monthly", "0.6"),
    ]
    rows = []
    for path, freq, prio in urls:
        loc = html.escape(f"{base}{path}")
        rows.append(
            f"  <url>\n"
            f"    <loc>{loc}</loc>\n"
            f"    <lastmod>{today}</lastmod>\n"
            f"    <changefreq>{freq}</changefreq>\n"
            f"    <priority>{prio}</priority>\n"
            f"  </url>"
        )
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "\n".join(rows)
        + "\n</urlset>\n"
    )
    return xml.encode("utf-8")


def build_ads_txt(pub_id: str) -> bytes:
    pid = (pub_id or "").strip()
    if pid:
        if not pid.startswith("pub-"):
            pid = f"pub-{pid}"
        return f"google.com, {pid}, DIRECT, f08c47fec0942fa0\n".encode("utf-8")
    return (
        "# ICTUS Football ads.txt\n"
        "# Set ADSENSE_PUB_ID (e.g. pub-1234567890123456) in Render Environment Variables once approved.\n"
    ).encode("utf-8")
