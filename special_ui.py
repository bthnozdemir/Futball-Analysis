"""Server-gated HTML fragments for Approved Special Mode & Admin Panel.

NEVER included in public GET / HTML! Served strictly via JWT-verified GET /api/special_bundle
(HTTP 403 for unauthenticated or unapproved visitors). Admin view & nav button are included
ONLY when the verified caller email matches ADMIN_EMAIL.
"""

from __future__ import annotations

SPECIAL_WK_TAB_HTML = (
    '<button id="wk-st-value" type="button" class="wk-st-btn val-tab special-only" role="tab" aria-selected="false" onclick="setWeeklyStatus(\'value\', this)">'
    '<span class="ms" style="font-size:14px">auto_awesome</span>'
    '<span id="wk-st-val-lbl">Yüksek Değerli</span>'
    '<span id="wk-st-val-cnt" class="wk-st-cnt">0</span>'
    '</button>'
)

SPECIAL_WK_FLT_HTML = (
    '<button class="seg-btn special-only" onclick="filterMatches(\'sportoto\', this)">15\'li Liste</button>'
)

SPECIAL_NAV_PLANNER_HTML = (
    '<button id="nav-sportoto" class="seg-btn special-only" role="tab" onclick="switchView(\'sportoto\')">15\'li Planlayıcı</button>'
)

SPECIAL_NAV_PLANS_HTML = (
    '<button id="nav-plans" class="seg-btn special-only" role="tab" onclick="switchView(\'plans\')">Planlarım</button>'
)

ADMIN_NAV_HTML = (
    '<button id="nav-admin" class="seg-btn" role="tab" onclick="switchView(\'admin\')">Admin</button>'
)

SPECIAL_MNAV_1_HTML = (
    '<button id="mnav-sportoto" class="mob-nbtn special-only" onclick="mobSwitch(\'sportoto\')">'
    '<span class="ms">grid_view</span><span id="mnav-sportoto-lbl">Planlayıcı</span>'
    '</button>'
)

SPECIAL_MNAV_2_HTML = (
    '<button id="mnav-plans" class="mob-nbtn special-only" onclick="mobSwitch(\'plans\')">'
    '<span class="ms">bookmark_added</span><span id="mnav-plans-lbl">Planlarım</span>'
    '</button>'
)

SPECIAL_VIEWS_HTML = """
  <section id="view-sportoto" class="view mode-wizard">
    <div id="toto-pending-box" class="toto-pending-card">
      <div class="toto-pending-ico"><span class="ms">schedule</span></div>
      <h2 id="toto-pending-title">Yeni Haftanın 15 Maçlık Listesi Çok Yakında Yüklenecek</h2>
      <p id="toto-pending-desc">Önceki haftanın tüm karşılaşmaları tamamlandı. Yeni haftanın 15 maçlık programı hazır olduğunda burada görüntülenecektir.</p>
      <div class="toto-pending-acts">
        <button type="button" class="btn btn-primary" onclick="openWeeklyMatches()"><span class="ms">event_note</span> Haftanın Maçlarına Git</button>
        <button type="button" class="btn btn-secondary" onclick="switchView('plans')"><span class="ms">bookmark</span> Kayıtlı Planlarım</button>
      </div>
    </div>

    <div id="toto-wizard" class="toto-wizard">
      <div class="wiz-head">
        <span class="wiz-badge"><span class="ms" style="font-size:14px">tune</span><span id="wiz-badge-txt">Adım Adım Kolon Planlayıcı</span></span>
        <h2 id="wiz-title" class="wiz-title">Planını 3 Basit Seçimle Hazırla</h2>
        <p id="wiz-sub" class="wiz-sub">Tercihlerini seç, ICTUS 15 maçlık listeyi en yüksek 14+ ve 15/15 kapsama verimi için 5 tekrarsız bloğa dağıtsın.</p>
      </div>

      <div class="wiz-block">
        <label class="wiz-lbl" for="wiz-cols-input"><span class="wiz-num">1</span><span id="wiz-q1">Maksimum kaç kolon planlamak istersiniz?</span></label>
        <div class="wiz-stepper">
          <button type="button" class="wiz-step-btn" onclick="stepWizardCols(-1)" aria-label="Kolon azalt">−</button>
          <div class="wiz-num-box">
            <input id="wiz-cols-input" type="text" inputmode="numeric" pattern="[0-9]*" value="48" autocomplete="off" oninput="onWizardColsInput(this)" onkeydown="if(event.key==='Enter') completeTotoWizard()" />
            <span id="wiz-unit-lbl">Kolon</span>
          </div>
          <button type="button" class="wiz-step-btn" onclick="stepWizardCols(1)" aria-label="Kolon artır">+</button>
        </div>
        <div class="wiz-presets">
          <button type="button" class="wiz-pbtn" data-wcols="24" onclick="setWizardCols(24)">24</button>
          <button type="button" class="wiz-pbtn active" data-wcols="48" onclick="setWizardCols(48)">48</button>
          <button type="button" class="wiz-pbtn" data-wcols="100" onclick="setWizardCols(100)">100</button>
          <button type="button" class="wiz-pbtn" data-wcols="250" onclick="setWizardCols(250)">250</button>
          <button type="button" class="wiz-pbtn" data-wcols="500" onclick="setWizardCols(500)">500</button>
          <button type="button" class="wiz-pbtn" data-wcols="1000" onclick="setWizardCols(1000)">1.000</button>
        </div>
      </div>

      <div class="wiz-block">
        <div class="wiz-lbl"><span class="wiz-num">2</span><span id="wiz-q2">Kolon kapasitesi nasıl kullanılsın?</span></div>
        <div class="wiz-opt-grid">
          <button type="button" id="wiz-cap-fp" class="wiz-opt active" onclick="setWizardCap('fp')">
            <div class="wiz-opt-top"><b id="wiz-cap-fp-t">En Verimli Noktayı Hesapla</b><span class="wiz-opt-rec" id="wiz-rec-1">Önerilen</span></div>
            <p id="wiz-cap-fp-d">Tavan altında kolon başına en yüksek 14+ / 15 kapsama verimini veren optimum sayıyı otomatik seçer.</p>
          </button>
          <button type="button" id="wiz-cap-exact" class="wiz-opt" onclick="setWizardCap('exact')">
            <div class="wiz-opt-top"><b id="wiz-cap-ex-t">Tam Kapasite Kullan</b></div>
            <p id="wiz-cap-ex-d">Belirlediğin kolon sayısının tamamını A-E blokları arasında en yüksek kapsama için dağıtır.</p>
          </button>
        </div>
      </div>

      <div class="wiz-block">
        <div class="wiz-lbl"><span class="wiz-num">3</span><span id="wiz-q3">Dağılım stratejiniz hangisi olsun?</span></div>
        <div class="wiz-opt-grid">
          <button type="button" id="wiz-risk-bal" class="wiz-opt active" onclick="setWizardRisk('balanced')">
            <div class="wiz-opt-top"><b id="wiz-risk-bal-t">Dengeli</b><span class="wiz-opt-rec" id="wiz-rec-2">Önerilen</span></div>
            <p id="wiz-risk-bal-d">14+ ve 15/15 kapsama verimini optimize ederken 12+/13+ korumasını dengeler (yalnızca istatistiksel kombinasyon aracı; sonuç garantisi vermez).</p>
          </button>
          <button type="button" id="wiz-risk-ev" class="wiz-opt" onclick="setWizardRisk('contrarian')">
            <div class="wiz-opt-top"><b id="wiz-risk-ev-t">Sürprizlere Açık</b></div>
            <p id="wiz-risk-ev-d">Toplumun aşırı yığıldığı favorilerde ayrışarak sürpriz senaryoları daha fazla kapsar.</p>
          </button>
        </div>
      </div>

      <div class="wiz-actions">
        <button type="button" id="wiz-go-btn" class="wiz-go-btn" onclick="completeTotoWizard()">
          <span id="wiz-go-txt">Planlayıcıyı Hazırla</span><span class="ms">arrow_forward</span>
        </button>
        <button type="button" id="wiz-skip-lnk" class="wiz-skip-lnk" onclick="completeTotoWizard(true)">Doğrudan tabloya geç</button>
      </div>
    </div>

    <div id="toto-studio-panel" class="panel toto-panel">
      <div class="toto-bar">
        <div class="toto-bar-group">
          <div class="budget-field">
            <input id="or-budget-input" type="text" inputmode="numeric" pattern="[0-9]*" value="48" aria-label="Kolon Sayısı" oninput="this.value=this.value.replace(/\D+/g,'')" onkeydown="if(event.key==='Enter') runORFromInput()" />
            <span id="lbl-col-unit">Kolon</span>
          </div>
          <button class="btn btn-primary" onclick="runORFromInput()">Dağılım Hesapla</button>
          <div class="seg" title="Tam Kapasite girdiğin kolon sayısının tamamını dağıtır; Verimli Nokta ise tavan altında kolon başına en yüksek 12+ verimini otomatik seçer">
            <button id="or-bm-exact" class="seg-btn" onclick="setORBudgetMode('exact', this)">Tam Kapasite</button>
            <button id="or-bm-fp" class="seg-btn active" onclick="setORBudgetMode('fp', this)">Verimli Nokta</button>
          </div>
          <button id="btn-export-xlsx" class="btn btn-secondary" onclick="exportColumnPlanXLSX()" title="Tüm 15 maç tahminlerini ve A-E bloklarını Excel (.xlsx) dosyası olarak indir"><span class="ms" style="font-size:16px">download</span><span id="btn-export-xlsx-txt">Excel (.xlsx)</span></button>
          <button id="btn-save-plan" class="btn btn-save-plan" onclick="saveCurrentWeeklyPlan()" title="Bu haftanın planını profiline kaydet ve canlı takip et (haftada 1 hak)"><span class="ms" style="font-size:16px">bookmark_add</span><span id="btn-save-plan-txt">Haftalık Planı Kaydet</span></button>
          <button id="btn-clear-locks" class="btn btn-secondary btn-lock-clear" onclick="clearAllLocks()" style="display:none"><span class="ms" style="font-size:16px">lock_open</span><span id="btn-clear-locks-txt">Kilitleri Temizle</span></button>
          <button id="btn-reset-rec" class="btn btn-secondary" onclick="resetToRecommended()" style="display:none">Öneriye Dön</button>
        </div>

        <div class="preset-row">
          <button class="preset-btn" data-cols="24" onclick="setORBudget(240)">24</button>
          <button class="preset-btn active" data-cols="48" onclick="setORBudget(480)">48</button>
          <button class="preset-btn" data-cols="100" onclick="setORBudget(1000)">100</button>
          <button class="preset-btn" data-cols="250" onclick="setORBudget(2500)">250</button>
          <button class="preset-btn" data-cols="500" onclick="setORBudget(5000)">500</button>
          <button class="preset-btn" data-cols="5000" onclick="setORBudget(50000)">5.000</button>
          <button class="preset-btn max-pct" data-cols="14348907" onclick="applyBudgetDirectly(143489070, true)" title="15 maçın tamamı 1-X-2 kapalı (%100 kapsama · 14.348.907 kolon)">%100</button>
        </div>

        <div class="toto-bar-group">
          <div class="seg">
            <button id="or-m-bal" class="seg-btn active" onclick="setORMode('balanced', this)" title="En yüksek 12+–15 olasılık dengesini 5 blokla optimize eder">Dengeli</button>
            <button id="or-m-ev" class="seg-btn" onclick="setORMode('contrarian', this)" title="Toplum dağılımından ayrışan sürpriz senaryolara ağırlık verir">Sürprizlere Açık</button>
          </div>
          <button class="btn btn-secondary btn-sm" onclick="openTotoWizard()" title="Kurulum sihirbazını tekrar aç"><span class="ms" style="font-size:15px">tune</span></button>
          <button class="btn btn-secondary btn-sm" onclick="startTotoTour(true)" title="Adım adım kullanım rehberini başlat"><span class="ms" style="font-size:15px">help</span> <span id="btn-tour-lbl">Rehber</span></button>
        </div>
      </div>

      <div class="mob-toto-summary">
        <div class="mts-line">
          <span id="mob-sum-main" class="mts-txt">48 Kolon, Dengeli</span>
          <span id="mob-sum-sub" class="mts-sub">· 5 blok</span>
        </div>
        <div style="display:flex;gap:6px;flex-shrink:0">
          <button class="btn btn-secondary btn-sm" onclick="startTotoTour(true)" aria-label="Rehber"><span class="ms" style="font-size:16px">help</span></button>
          <button class="btn btn-secondary btn-sm" onclick="openMobBudgetSheet()">Değiştir</button>
        </div>
      </div>
      <div id="toto-fp-strip" class="toto-fp-strip"></div>
      <div id="mob-col-tabs" class="mob-col-tabs"></div>
      <div id="mob-col-bar" class="mob-col-bar"></div>
      <div id="mob-toto-list" class="mob-toto-list"></div>

      <div class="toto-table-wrap">
        <table class="toto-tbl">
          <thead id="or-thead"></thead>
          <tbody id="or-tbody"></tbody>
        </table>
      </div>

      <div class="toto-footer">
        <div class="tf-cost">
          <div id="tlb-cost-big" class="tf-cost-val">48 Kolon</div>
          <div id="tlb-cost-sub" class="tf-cost-meta">48 farklı kombinasyon (tekrar yok)</div>
        </div>
        <div id="tlb-probs" class="tf-probs"></div>
        <div id="tlb-classic-note" class="tf-delta"></div>
      </div>
    </div>
    <div id="planner-ad-slot" class="ad-lb-wrap pad-top" aria-label="Sponsor"></div>
  </section>

  <section id="view-plans" class="view">
    <div class="plans-ad-stage">
      <aside class="wk-ad-rail ad-rail-left" data-side="left" aria-label="Sponsor"></aside>
      <div id="plans-root" class="plans-wrap"></div>
      <aside class="wk-ad-rail ad-rail-right" data-side="right" aria-label="Sponsor"></aside>
    </div>
  </section>
"""

ADMIN_VIEW_HTML = """
  <section id="view-admin" class="view">
    <div id="admin-root" class="plans-wrap"></div>
  </section>
"""

SPECIAL_OVERLAYS_HTML = """
<div id="mob-sheet" class="overlay-mask sheet-mask" onclick="if(event.target.id==='mob-sheet') closeMobBudgetSheet()">
  <div class="sheet-card" role="dialog" aria-modal="true">
    <div style="display:flex;align-items:center;justify-content:space-between">
      <span class="panel-title">Kolon Sayısı ve Strateji</span>
      <button class="icon-close" onclick="closeMobBudgetSheet()" aria-label="Kapat"><span class="ms">close</span></button>
    </div>
    <div style="display:flex;gap:8px;align-items:center">
      <div class="budget-field" style="flex:1;height:44px">
        <input id="mob-budget-input" type="text" inputmode="numeric" pattern="[0-9]*" value="48" oninput="this.value=this.value.replace(/\D+/g,'')" style="width:100%" />
        <span id="mob-col-unit">Kolon</span>
      </div>
      <button class="btn btn-primary" onclick="applyMobBudgetSheet()">Uygula</button>
    </div>
    <div class="preset-row">
      <button class="preset-btn" data-cols="24" onclick="pickMobPreset(240)">24</button>
      <button class="preset-btn" data-cols="48" onclick="pickMobPreset(480)">48</button>
      <button class="preset-btn" data-cols="100" onclick="pickMobPreset(1000)">100</button>
      <button class="preset-btn" data-cols="250" onclick="pickMobPreset(2500)">250</button>
      <button class="preset-btn" data-cols="500" onclick="pickMobPreset(5000)">500</button>
      <button class="preset-btn" data-cols="5000" onclick="pickMobPreset(50000)">5.000</button>
      <button class="preset-btn max-pct" data-cols="14348907" onclick="closeMobBudgetSheet();applyBudgetDirectly(143489070, true)">%100</button>
    </div>
    <div class="seg seg-fill">
      <button id="mob-bm-exact" class="seg-btn" onclick="pickMobBudgetMode('exact')">Tam Kapasite</button>
      <button id="mob-bm-fp" class="seg-btn active" onclick="pickMobBudgetMode('fp')">Verimli Nokta (≤ Tavan)</button>
    </div>
    <div class="seg seg-fill">
      <button id="mob-m-bal" class="seg-btn active" onclick="pickMobMode('balanced')">Dengeli</button>
      <button id="mob-m-ev" class="seg-btn" onclick="pickMobMode('contrarian')">Ayrışmalı</button>
    </div>
    <button id="mob-btn-reset" class="btn btn-secondary" onclick="resetToRecommended();closeMobBudgetSheet()" style="display:none">Öneriye Dön</button>
  </div>
</div>

<div id="tour-layer" class="tour-layer" role="dialog" aria-modal="true" aria-label="Kolon Planlayıcı Rehberi">
  <div id="tour-scrim-t" class="tour-scrim"></div>
  <div id="tour-scrim-b" class="tour-scrim"></div>
  <div id="tour-scrim-l" class="tour-scrim"></div>
  <div id="tour-scrim-r" class="tour-scrim"></div>
  <div id="tour-ring" class="tour-ring"></div>
  <div id="tour-card" class="tour-card">
    <div class="tour-top">
      <span id="tour-step-pill" class="tour-step-pill">Adım 1 / 6</span>
    </div>
    <div id="tour-title" class="tour-title"></div>
    <div id="tour-body" class="tour-body"></div>
    <div id="tour-status" class="tour-status"></div>
    <div class="tour-btns">
      <button type="button" id="tour-prev-btn" class="btn btn-secondary btn-sm" onclick="prevTourStep()">Geri</button>
      <button type="button" id="tour-next-btn" class="btn btn-primary btn-sm" onclick="nextTourStep()">İleri →</button>
    </div>
  </div>
  <button type="button" id="tour-skip-btn" class="tour-skip-btn" onclick="endTotoTour()">
    <span id="tour-skip-txt">Rehberi Atla</span> <span class="ms" style="font-size:16px">skip_next</span>
  </button>
</div>
"""


def build_special_ui_payload(is_admin: bool) -> dict:
    """Return server-gated HTML fragments strictly for verified Special Mode / Admin users."""
    return {
        "wk_tab": SPECIAL_WK_TAB_HTML,
        "wk_flt": SPECIAL_WK_FLT_HTML,
        "nav_planner": SPECIAL_NAV_PLANNER_HTML,
        "nav_plans": SPECIAL_NAV_PLANS_HTML + (ADMIN_NAV_HTML if is_admin else ""),
        "mnav_1": SPECIAL_MNAV_1_HTML,
        "mnav_2": SPECIAL_MNAV_2_HTML,
        "views": SPECIAL_VIEWS_HTML + (ADMIN_VIEW_HTML if is_admin else ""),
        "overlays": SPECIAL_OVERLAYS_HTML,
    }
