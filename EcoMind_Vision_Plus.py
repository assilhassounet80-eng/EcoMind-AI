import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image, UnidentifiedImageError

st.set_page_config(page_title="EcoMind AI", page_icon="🌱", layout="wide")

# -------------------- DESIGN --------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'Cairo',sans-serif;}
.stApp {
 background:radial-gradient(circle at 8% 8%,#123b35 0%,transparent 32%),
 radial-gradient(circle at 92% 78%,#12304a 0%,transparent 34%),#071512;
 color:#f1fff8;
}
section[data-testid="stSidebar"] {background:linear-gradient(180deg,#102c27,#091a18);}
.hero {padding:38px 24px;border-radius:24px;background:linear-gradient(120deg,#124d3e,#087e72,#123b55);
 border:1px solid #39b99b;text-align:center;margin-bottom:22px;box-shadow:0 12px 40px #00000055;}
.hero h1 {font-size:clamp(32px,5vw,50px);font-weight:800;color:white;}
.hero p {color:#d5fff0;font-size:17px;}
.section-title {color:#7cf2c1;font-size:27px;font-weight:800;margin:18px 0 8px;}
.eco-card {background:linear-gradient(145deg,#14352e,#102522);border:1px solid #286b58;
 border-radius:18px;padding:18px;min-height:150px;margin-bottom:10px;box-shadow:0 8px 25px #00000035;}
.eco-card h3 {color:#79f2c0;} .eco-card p {color:#e0f5ec;}
.stButton>button {background:linear-gradient(90deg,#12a879,#087e72);color:white;border:0;border-radius:12px;font-weight:700;}
div[data-testid="stFileUploader"] {background:#102b25;border:1px dashed #42c99a;border-radius:15px;padding:12px;}
</style>
""", unsafe_allow_html=True)

# -------------------- LANGUAGE --------------------
with st.sidebar:
    st.markdown("## 🌍 EcoMind AI")
    language = st.selectbox("Language / اللغة", ["العربية", "English"])
    st.divider()
    st.caption("مختبر بيئي يجمع بين الذكاء الاصطناعي وإعادة التدوير." if language == "العربية"
               else "An environmental lab combining AI and recycling.")
is_ar = language == "العربية"

T = {
"ar": {
"subtitle":"من النفايات نصنع المستقبل",
"hero":"مختبر ذكي يحوّل التحديات البيئية إلى فرص ابتكار",
"ideas":"✨ مختبر الأفكار الإبداعية",
"intro":"اكتشفي كيف يمكن تحويل بعض النفايات النظيفة إلى أشياء مفيدة.",
"recognition":"🤖 التعرف الذكي على النفايات",
"recognition_intro":"ارفعي صورة واضحة لنفاية واحدة، وسيحاول النموذج المحلي تحديد نوعها.",
"upload":"اختاري صورة","analyze":"🔍 حلّل الصورة","loading":"جارٍ تحليل الصورة...",
"missing":"لم يتم العثور على ملف النموذج wastewise-yolo.onnx.",
"missing_help":"ضعي ملف النموذج في المجلد الرئيسي EcoMindAI، وليس داخل مجلد app.py.",
"result":"النتيجة المتوقعة","confidence":"نسبة ثقة النموذج",
"caution":"هذه النسبة تقدير صادر عن النموذج وليست ضمانًا لصحة التصنيف. تحققي من النتيجة.",
"advice":"💡 نصيحة بيئية","steps":"📋 خطوات الإنجاز","safety":"⚠️ تنبيه السلامة",
"about":"🌍 عن المشروع",
"about_text":"EcoMind AI مشروع تجريبي يوظّف نموذجًا محليًا للذكاء الاصطناعي للمساعدة في التعرّف على أنواع من النفايات، ثم يقترح أفكارًا آمنة لإعادة الاستخدام والفرز.",
"offline":"يعمل تحليل الصور محليًا بعد توفير ملف النموذج والمكتبات؛ لا يحتاج إلى إرسال الصورة إلى خدمة ذكاء اصطناعي خارجية.",
"footer":"الابتكار اليوم • الاستدامة غدًا","image_error":"تعذّر فتح الصورة. جرّبي صورة بصيغة JPG أو PNG.",
"analysis_error":"حدث خطأ أثناء التحليل:","material":"المادة الأساسية"
},
"en": {
"subtitle":"Turning Waste Into Tomorrow","hero":"An intelligent lab transforming environmental challenges into innovation",
"ideas":"✨ Creative Eco Lab","intro":"Discover how clean waste materials can become useful objects.",
"recognition":"🤖 Smart Waste Recognition",
"recognition_intro":"Upload a clear image of one waste item. The local model will try to identify it.",
"upload":"Choose an image","analyze":"🔍 Analyze image","loading":"Analyzing image...",
"missing":"The model file wastewise-yolo.onnx was not found.",
"missing_help":"Place the model file in the main EcoMindAI folder, not inside the app.py folder.",
"result":"Predicted result","confidence":"Model confidence",
"caution":"This is the model's estimate, not a guarantee of accuracy. Please verify the result.",
"advice":"💡 Eco Advice","steps":"📋 Project steps","safety":"⚠️ Safety note",
"about":"🌍 About the project",
"about_text":"EcoMind AI is a prototype using a local AI model to help recognize waste categories and suggest safe reuse and sorting ideas.",
"offline":"Image analysis runs locally once the model file and libraries are installed; the image is not sent to an external AI service.",
"footer":"Innovation Today • Sustainability Tomorrow","image_error":"The image could not be opened. Try a JPG or PNG image.",
"analysis_error":"An error occurred during analysis:","material":"Main material"
}}
t = T["ar" if is_ar else "en"]

# -------------------- MODEL CLASSES + ADVICE --------------------
CLASS_NAMES = ["Battery","Organic","Cardboard","Glass","Metal","Paper","Plastic","Trash"]
ARABIC_NAMES = ["بطارية","نفايات عضوية","كرتون","زجاج","معدن","ورق","بلاستيك","نفايات عامة"]

ECO_ADVICE = {
"Battery":{"ar":("🔋 البطاريات","لا تفتحي البطاريات ولا تضعيها مع النفايات العادية. سلّميها إلى نقطة جمع مخصّصة إن توفرت."),
"en":("🔋 Batteries","Do not open batteries or place them with ordinary waste. Use a designated collection point where available.")},
"Organic":{"ar":("🌿 النفايات العضوية","يمكن تحويل بقايا النباتات والفواكه المناسبة إلى سماد، مع تجنّب اللحوم ومشتقات الحليب والزيوت."),
"en":("🌿 Organic waste","Suitable plant and fruit scraps can be composted. Avoid meat, dairy products, and oils.")},
"Cardboard":{"ar":("📦 الكرتون","يمكن تحويل الكرتون النظيف والجاف إلى منظمات مكتبية أو علب تخزين."),
"en":("📦 Cardboard","Clean, dry cardboard can become desk organizers or storage boxes.")},
"Glass":{"ar":("🫙 الزجاج","يمكن إعادة استعمال الأوعية الزجاجية السليمة بعد تنظيفها. لا تستعملي الزجاج المتشقق أو المكسور."),
"en":("🫙 Glass","Intact glass containers can be cleaned and reused. Never use cracked or broken glass.")},
"Metal":{"ar":("🥫 المعادن","اجمعي العلب المعدنية الفارغة والنظيفة لإرسالها إلى مسار إعادة التدوير المناسب."),
"en":("🥫 Metal","Collect empty, clean metal cans for an appropriate recycling stream.")},
"Paper":{"ar":("📄 الورق","استعملي الأوراق النظيفة من الجهتين، واجمعي الورق الجاف لإعادة التدوير."),
"en":("📄 Paper","Use clean paper on both sides and collect dry paper for recycling.")},
"Plastic":{"ar":("♻️ البلاستيك","يمكن تنظيف بعض القوارير البلاستيكية وإعادة استعمالها في الزراعة والزينة، وفق نوع البلاستيك."),
"en":("♻️ Plastic","Some plastic bottles can be cleaned and reused for gardening or decoration, depending on the plastic type.")},
"Trash":{"ar":("🗑️ نفايات عامة","افصلي المواد القابلة للتدوير عن النفايات الأخرى حسب نظام الفرز المحلي."),
"en":("🗑️ General waste","Separate recyclable materials according to the local sorting system.")}
}

# -------------------- PROJECT GALLERY + INTERACTIVE DETAIL PAGES --------------------
projects = [
{"icon":"🪴","ar":"حديقة عمودية ذكية","en":"Smart Vertical Garden","material":"Plastic",
"desc_ar":"تحويل القوارير البلاستيكية النظيفة إلى أوعية نباتات مرتبة عموديًا.",
"desc_en":"Turn clean plastic bottles into a compact vertical plant garden.",
"materials_ar":["قوارير بلاستيكية نظيفة وسليمة","تربة ونباتات صغيرة","خيط تثبيت أو حامل مناسب"],
"materials_en":["Clean intact plastic bottles","Soil and small plants","Suitable mounting support"],
"steps_ar":["اختاري قوارير نظيفة وسليمة.","اغسليها واتركيها حتى تجف.","بمساعدة شخص بالغ، جهّزي فتحات التصريف والتثبيت.","أضيفي التربة والنباتات الصغيرة.","ثبّتي الحديقة في مكان مستقر وتابعي سقي النباتات."],
"steps_en":["Choose clean, intact bottles.","Wash and dry them.","With adult help, prepare drainage and mounting.","Add soil and small plants.","Secure the garden in a stable place and water the plants."],
"safety_ar":"أي قصّ أو تثبيت يجب أن يتم بمساعدة شخص بالغ.",
"safety_en":"An adult should help with any cutting or mounting.",
"diagram":"bottles"},
{"icon":"💡","ar":"مصباح ديكوري","en":"Decorative Lamp","material":"Cardboard",
"desc_ar":"تصميم غطاء زخرفي من الكرتون حول مصباح LED بارد.",
"desc_en":"Create a cardboard decorative shade around a cool LED light.",
"materials_ar":["كرتون نظيف وجاف","غراء مدرسي أو شريط لاصق","مصباح LED بارد جاهز"],
"materials_en":["Clean dry cardboard","School glue or tape","A ready-made cool LED light"],
"steps_ar":["استعملي كرتونًا نظيفًا وجافًا.","ارسمي أشكالًا زخرفية بسيطة.","اطلبي مساعدة شخص بالغ عند قصّ الأشكال.","زيّني القطع وثبّتيها بالغراء المناسب.","ضعي مصباح LED باردًا بعيدًا عن الورق."],
"steps_en":["Use clean, dry cardboard.","Draw simple decorative shapes.","Ask an adult to help cut the shapes.","Decorate and attach the pieces with suitable glue.","Place a cool LED light away from paper."],
"safety_ar":"لا تستعملي الشموع أو المصابيح الساخنة مع الكرتون.",
"safety_en":"Never use candles or hot bulbs with cardboard.",
"diagram":"lamp"},
{"icon":"🫙","ar":"مزهرية فنية","en":"Artistic Vase","material":"Glass",
"desc_ar":"تحويل وعاء زجاجي سليم إلى مزهرية للزينة.",
"desc_en":"Turn an intact glass jar into a decorative vase.",
"materials_ar":["وعاء زجاجي سليم بلا شقوق","خيط أو ورق ملوّن","غراء مناسب للزينة"],
"materials_en":["An intact glass jar with no cracks","String or colored paper","Suitable craft glue"],
"steps_ar":["اختاري وعاءً زجاجيًا سليمًا بلا شقوق.","اغسليه وجففيه جيدًا.","زيّنيه بالخيط أو الورق أو الألوان المناسبة.","اتركي الزينة حتى تجف.","استعمليه للزهور أو للزينة إذا كان ثابتًا."],
"steps_en":["Choose an intact jar with no cracks.","Wash and dry it well.","Decorate it with string, paper, or suitable paint.","Allow the decoration to dry.","Use it for flowers or decoration if stable."],
"safety_ar":"لا تستعملي الزجاج المكسور أو المتشقق، واطلبي مساعدة شخص بالغ عند التعامل معه.",
"safety_en":"Do not use broken or cracked glass; ask an adult to help handle it.",
"diagram":"vase"},
{"icon":"🌿","ar":"سماد طبيعي","en":"Natural Compost","material":"Organic",
"desc_ar":"استعمال بقايا نباتية مناسبة لصنع سماد منزلي بسيط.",
"desc_en":"Use suitable plant scraps to make simple compost.",
"materials_ar":["بقايا نباتات وفواكه مناسبة","أوراق جافة","وعاء سماد مخصص"],
"materials_en":["Suitable plant and fruit scraps","Dry leaves","A compost container"],
"steps_ar":["اجمعي بقايا النباتات والفواكه المناسبة فقط.","ضعيها في وعاء سماد مخصص.","أضيفي مواد جافة مثل الأوراق.","تابعي الرطوبة والتهوية بمساعدة شخص بالغ.","استعملي السماد بعد تحلله بالشكل المناسب."],
"steps_en":["Collect only suitable plant and fruit scraps.","Place them in a compost container.","Add dry material such as leaves.","Monitor moisture and airflow with adult guidance.","Use the compost once properly decomposed."],
"safety_ar":"تجنّبي اللحوم ومشتقات الحليب والزيوت، واطلبي إرشاد شخص بالغ.",
"safety_en":"Avoid meat, dairy, and oils; ask an adult for guidance.",
"diagram":"compost"},
{"icon":"📚","ar":"منظّم مكتبي","en":"Desk Organizer","material":"Cardboard",
"desc_ar":"تحويل علب الكرتون إلى أقسام لترتيب الأقلام والأدوات.",
"desc_en":"Turn cardboard boxes into compartments for stationery.",
"materials_ar":["علب كرتونية نظيفة","ورق ملوّن للزينة","غراء مدرسي وشريط لاصق"],
"materials_en":["Clean cardboard boxes","Colored paper for decoration","School glue and tape"],
"steps_ar":["اجمعي علبًا كرتونية نظيفة.","حدّدي ارتفاع كل قسم حسب الأدوات.","اطلبي مساعدة شخص بالغ عند القص.","ثبّتي الأقسام بالغراء أو الشريط اللاصق.","زيّني المنظّم ورتّبي أدواتك."],
"steps_en":["Collect clean cardboard boxes.","Choose each compartment's height.","Ask an adult to help with cutting.","Attach compartments with glue or tape.","Decorate the organizer and arrange your supplies."],
"safety_ar":"استعملي أدوات آمنة واطلبي المساعدة عند القص.",
"safety_en":"Use safe tools and ask for help when cutting.",
"diagram":"organizer"},
{"icon":"🎨","ar":"فن إعادة التدوير","en":"Recycled Art","material":"Mixed",
"desc_ar":"إنشاء لوحة فنية من مواد نظيفة وآمنة قابلة لإعادة الاستخدام.",
"desc_en":"Create artwork from clean and safe reusable materials.",
"materials_ar":["قاعدة من الكرتون","قصاصات ورق وأغطية نظيفة","غراء مدرسي وألوان"],
"materials_en":["A cardboard base","Clean paper scraps and caps","School glue and colors"],
"steps_ar":["اختاري مواد نظيفة مثل الورق والكرتون والأغطية.","خطّطي لشكل اللوحة قبل البدء.","رتّبي المواد فوق قاعدة كرتونية.","ثبّتيها بالغراء المدرسي.","اكتبي بطاقة تشرح فكرة العمل."],
"steps_en":["Choose clean materials such as paper, cardboard, and caps.","Plan the artwork before starting.","Arrange materials on a cardboard base.","Attach them with school glue.","Add a card explaining the idea."],
"safety_ar":"لا تستعملي مواد حادة أو مجهولة أو ملوثة.",
"safety_en":"Do not use sharp, unknown, or contaminated materials.",
"diagram":"art"}
]

def project_diagram(kind, is_ar):
    # A clean, self-contained vector illustration: works offline and needs no extra images.
    labels = {
      "bottles": ("قوارير ← نباتات" if is_ar else "Bottles → plants", "🌱"),
      "lamp": ("كرتون + ضوء LED" if is_ar else "Cardboard + cool LED", "💡"),
      "vase": ("وعاء مزخرف" if is_ar else "Decorated jar", "🌼"),
      "compost": ("بقايا نباتية ← سماد" if is_ar else "Plant scraps → compost", "♻️"),
      "organizer": ("علب ← تنظيم" if is_ar else "Boxes → organizer", "✏️"),
      "art": ("مواد مستعملة ← فن" if is_ar else "Used materials → art", "🎨")
    }
    label, symbol = labels[kind]
    return f"""
    <div style="background:linear-gradient(135deg,#123b32,#102b35);border:1px solid #43bd91;
    border-radius:22px;padding:24px;text-align:center;margin:12px 0 22px;">
      <div style="font-size:76px;line-height:1.4;">{symbol}</div>
      <div style="display:flex;align-items:center;justify-content:center;gap:14px;flex-wrap:wrap;">
        <div style="background:#e3fff1;color:#124333;border-radius:16px;padding:14px 18px;font-size:25px;">♻️</div>
        <div style="font-size:30px;color:#8cf4c6;">➜</div>
        <div style="background:#e3fff1;color:#124333;border-radius:16px;padding:14px 18px;font-size:25px;">{symbol}</div>
      </div>
      <h3 style="color:#dffff0;margin-top:18px;">{label}</h3>
      <p style="color:#b8e8d5;margin-bottom:0;">{"رسم توضيحي مبسّط لفكرة المشروع" if is_ar else "A simple visual concept for this project"}</p>
    </div>
    """

if "eco_page" not in st.session_state:
    st.session_state.eco_page = "home"

if st.session_state.eco_page == "home":
    st.markdown(f'<div class="section-title">{t["ideas"]}</div>', unsafe_allow_html=True)
    st.write(t["intro"])
    for start_index in range(0, len(projects), 2):
        cols = st.columns(2)
        for col, project in zip(cols, projects[start_index:start_index+2]):
            with col:
                project_title = project["ar"] if is_ar else project["en"]
                project_desc = project["desc_ar"] if is_ar else project["desc_en"]
                st.markdown(f"""<div class="eco-card" style="min-height:210px;">
                <div style="font-size:48px;">{project['icon']}</div>
                <h3>{project_title}</h3><p>{project_desc}</p>
                <small style="color:#79f2c0;">{t['material']}: {project['material']}</small></div>""",
                unsafe_allow_html=True)
                if st.button(("✨ اكتشفي المشروع" if is_ar else "✨ Explore project"),
                             key=f"open_{start_index}_{project['diagram']}", use_container_width=True):
                    st.session_state.eco_page = project["diagram"]
                    st.rerun()
else:
    selected = next(p for p in projects if p["diagram"] == st.session_state.eco_page)
    project_title = selected["ar"] if is_ar else selected["en"]
    st.button("⬅️ العودة إلى مختبر الأفكار" if is_ar else "⬅️ Back to idea lab",
              on_click=lambda: st.session_state.update(eco_page="home"))
    st.markdown(f'<div class="section-title">{selected["icon"]} {project_title}</div>',
                unsafe_allow_html=True)
    st.write(selected["desc_ar"] if is_ar else selected["desc_en"])
    st.markdown(project_diagram(selected["diagram"], is_ar), unsafe_allow_html=True)

    left, right = st.columns([1, 1])
    with left:
        st.markdown("### 🧰 " + ("المواد اللازمة" if is_ar else "Materials needed"))
        for item in (selected["materials_ar"] if is_ar else selected["materials_en"]):
            st.markdown(f"- {item}")
    with right:
        st.markdown("### 🌍 " + ("فكرة المشروع" if is_ar else "Project idea"))
        st.info(selected["desc_ar"] if is_ar else selected["desc_en"])

    st.markdown("### 🪜 " + ("مراحل الإنجاز" if is_ar else "Step-by-step guide"))
    steps = selected["steps_ar"] if is_ar else selected["steps_en"]
    for number, step in enumerate(steps, 1):
        st.markdown(f"""<div class="eco-card" style="min-height:0;padding:14px 18px;margin-bottom:10px;">
        <span style="display:inline-block;background:#1aa879;color:white;border-radius:50%;
        width:34px;height:34px;text-align:center;line-height:34px;font-weight:bold;">{number}</span>
        <span style="margin-inline-start:12px;color:#effff7;">{step}</span></div>""",
        unsafe_allow_html=True)
    st.warning(("⚠️ تنبيه السلامة: " if is_ar else "⚠️ Safety note: ") +
               (selected["safety_ar"] if is_ar else selected["safety_en"]))
    if st.button("🏠 " + ("العودة للرئيسية" if is_ar else "Back to home"), use_container_width=True):
        st.session_state.eco_page = "home"
        st.rerun()

st.divider()

# -------------------- LOCAL ONNX MODEL --------------------
def find_model_path():
    script_dir = Path(__file__).resolve().parent
    possible_paths = [
        script_dir.parent / "wastewise-yolo.onnx",
        script_dir / "wastewise-yolo.onnx",
        Path.cwd() / "wastewise-yolo.onnx",
    ]
    for candidate in possible_paths:
        if candidate.is_file():
            return candidate
    return possible_paths[0]

@st.cache_resource
def load_model(model_path):
    return ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

def predict_waste(image, session):
    rgb = image.convert("RGB").resize((224, 224))
    array = np.asarray(rgb, dtype=np.float32) / 255.0
    tensor = np.transpose(array, (2, 0, 1))[np.newaxis, :, :, :]
    input_name = session.get_inputs()[0].name
    output = session.run(None, {input_name: tensor})[0]
    scores = np.asarray(output).reshape(-1)
    if scores.size != len(CLASS_NAMES):
        raise ValueError(f"Expected 8 output scores, received {scores.size}.")
    scores = scores - np.max(scores)
    probabilities = np.exp(scores)
    probabilities /= np.sum(probabilities)
    best = int(np.argmax(probabilities))
    return best, float(probabilities[best])

# -------------------- ECOVISION: VISUAL AI HUB --------------------
st.markdown("""
<div class="hero" style="padding:28px 18px;">
  <h1>👁️ EcoMind Vision AI</h1>
  <p>مختبر الصور • موسوعة بيئية مصوّرة • استوديو الابتكار</p>
  <p style="font-size:14px;">اكتشفي النفايات بالصور، افهمي أثرها، وحوّليها إلى أفكار نافعة.</p>
</div>
""", unsafe_allow_html=True)

vision_tab, encyclopedia_tab, creative_tab = st.tabs([
    "🤖 مختبر الرؤية ورحلة التدوير" if is_ar else "🤖 AI Vision & Recycling Journey",
    "🌍 الموسوعة المصوّرة" if is_ar else "🌍 Visual Encyclopedia",
    "🎨 استوديو الابتكار" if is_ar else "🎨 Innovation Studio"
])

with vision_tab:
    st.markdown("### 📸 " + ("حلّلي صورة نفاية" if is_ar else "Analyze a waste photo"))
    st.write("ارفعي صورة واضحة لعنصر واحد. سيستخدم المختبر نموذج EcoMind المحلي الموجود في جهازك." if is_ar else "Upload a clear photo of one item. The lab uses the EcoMind model stored on your device.")
    vision_upload = st.file_uploader("اختاري صورة للتحليل البصري" if is_ar else "Choose a photo for visual analysis", type=["jpg", "jpeg", "png"], key="vision_ai_upload")
    if vision_upload is not None:
        try:
            vision_image = Image.open(vision_upload).convert("RGB")
            st.image(vision_image, caption="الصورة المختارة" if is_ar else "Selected image", width=480)
            if st.button("✨ ابدأ التحليل الذكي" if is_ar else "✨ Start AI analysis", key="vision_analyze", use_container_width=True):
                model_file = find_model_path()
                if not model_file.is_file():
                    st.error(t["missing"])
                    st.info(t["missing_help"])
                else:
                    with st.spinner("النموذج يحلل الصورة..." if is_ar else "The model is analyzing the image..."):
                        vision_session = load_model(str(model_file))
                        vision_index, vision_confidence = predict_waste(vision_image, vision_session)
                    vision_label = ARABIC_NAMES[vision_index] if is_ar else CLASS_NAMES[vision_index]
                    st.success(("🤖 تعرّف النموذج على: " if is_ar else "🤖 Model prediction: ") + vision_label)
                    st.metric("درجة ثقة النموذج" if is_ar else "Model confidence", f"{vision_confidence*100:.1f}%")
                    vision_advice = ECO_ADVICE[CLASS_NAMES[vision_index]]["ar" if is_ar else "en"]
                    st.info(vision_advice[0] + " — " + vision_advice[1])
                    st.caption("النتيجة تقديرية وقد تتأثر بجودة الصورة والإضاءة؛ تحققي من نوع المادة قبل اتخاذ القرار." if is_ar else "This is an estimate and may be affected by image quality and lighting. Verify the material before acting.")

                    # -------------------- NEW: SMART RECYCLING JOURNEY --------------------
                    journey = {
                        "Battery": {
                            "title": ("رحلة البطارية الآمنة", "Battery safety journey"),
                            "stages": [("🔋", "التعرّف", "تحديدها كبطارية دون فتحها."), ("📦", "الفصل", "إبقاؤها منفصلة عن النفايات المنزلية."), ("🏢", "التسليم", "تسليمها لنقطة جمع معتمدة إن توفرت."), ("♻️", "المعالجة المختصة", "تُعالج في منشآت مختصة وفق القواعد المحلية.")],
                            "ideas": ("لا تُفتح ولا تُستعمل في مشروع منزلي. أفضل فكرة إبداعية هي إنشاء ملصق أو صندوق توعوي لجمع البطاريات بإشراف الكبار.", "Do not open or reuse it in a home project. A useful creative project is an awareness label or collection box supervised by an adult."),
                            "impact": ("الفصل الصحيح يساعد على تقليل التلوث وإتاحة معالجة المكونات بطريقة مختصة.", "Correct separation helps reduce pollution and enables specialist handling.")},
                        "Organic": {
                            "title": ("رحلة النفايات العضوية", "Organic waste journey"),
                            "stages": [("🍎", "الفرز", "اختيار بقايا نباتية مناسبة فقط."), ("🧺", "الجمع", "وضعها في وعاء مخصص ونظيف."), ("🍂", "التحلل", "تتحلل مع مواد جافة وتهوية مناسبة."), ("🌱", "الاستفادة", "يمكن أن ينتج عنها سماد للنباتات عند نضجها.")],
                            "ideas": ("يمكن إعداد ركن توعوي مصوّر يوضح تحويل قشور الفواكه وبقايا النباتات المناسبة إلى سماد. تجنبي اللحوم ومشتقات الحليب والزيوت.", "Create an illustrated awareness corner showing how suitable fruit and plant scraps can become compost. Avoid meat, dairy, and oils."),
                            "impact": ("التسميد المناسب يعيد بعض المواد العضوية إلى التربة ويقلل ما يذهب إلى القمامة.", "Suitable composting returns organic matter to soil and reduces waste sent to landfill.")},
                        "Cardboard": {
                            "title": ("رحلة الكرتون", "Cardboard journey"),
                            "stages": [("📦", "الفرز", "اختيار كرتون نظيف وجاف."), ("🗂️", "التجميع", "ترتيبه وفصله عن المواد المبللة."), ("🏭", "إعادة المعالجة", "يُحوّل في منشأة مختصة إلى ألياف ورقية."), ("📄", "منتج جديد", "تُستخدم الألياف لصنع منتجات ورقية جديدة.")],
                            "ideas": ("اصنعي منظّمًا مكتبيًا أو لوحة فنية من قطع كرتون نظيفة، باستعمال غراء مدرسي ومساعدة شخص بالغ عند القص.", "Make a desk organizer or art board from clean cardboard using school glue; ask an adult for help with cutting."),
                            "impact": ("فرز الكرتون الجاف يساعد على استرجاع الألياف وتقليل استهلاك مواد جديدة.", "Sorting dry cardboard helps recover fibers and reduce demand for new materials.")},
                        "Glass": {
                            "title": ("رحلة الزجاج", "Glass journey"),
                            "stages": [("🫙", "الفرز", "اختيار العبوات السليمة أو اتباع تعليمات الجمع المحلي."), ("🚚", "الجمع", "نقل الزجاج إلى مسار الجمع المناسب."), ("🏭", "المعالجة", "تنظيفه وفرزه ومعالجته في منشأة مختصة."), ("🫙", "الاستخدام من جديد", "قد يتحول إلى عبوات زجاجية جديدة.")],
                            "ideas": ("يمكن تزيين وعاء زجاجي سليم للزينة فقط بعد تنظيفه. لا تستعملي الزجاج المتشقق أو المكسور ولا تقصّيه.", "An intact glass jar may be decorated for display after cleaning. Never use cracked or broken glass or attempt to cut it."),
                            "impact": ("إعادة تدوير الزجاج وفق نظام الجمع المحلي تساعد على استرجاع مادة يمكن استخدامها مجددًا.", "Recycling glass through local collection systems recovers material for further use.")},
                        "Metal": {
                            "title": ("رحلة المعادن", "Metal journey"),
                            "stages": [("🥫", "الفرز", "تحديد العلب المعدنية الفارغة والنظيفة."), ("🧺", "الجمع", "وضعها في حاوية المعادن المناسبة."), ("🏭", "المعالجة", "تُفرز وتُعالج في منشآت مختصة."), ("🔩", "مادة مسترجعة", "يمكن أن تدخل في صناعة منتجات معدنية جديدة.")],
                            "ideas": ("أنجزي ملصقًا تعليميًا عن فرز العلب المعدنية. لا تستخدمي العلب ذات الحواف الحادة في الأعمال اليدوية.", "Create an educational poster about sorting metal cans. Do not use cans with sharp edges for crafts."),
                            "impact": ("استرجاع المعادن يقلل الحاجة إلى استخراج مواد خام جديدة.", "Recovering metals can reduce the need for newly extracted raw materials.")},
                        "Paper": {
                            "title": ("رحلة الورق", "Paper journey"),
                            "stages": [("📄", "الفرز", "اختيار الورق النظيف والجاف."), ("📚", "إعادة الاستخدام", "استعمال الجهتين قبل التخلص منه."), ("🧺", "الجمع", "تجميع الورق بشكل منفصل."), ("♻️", "منتج ورقي جديد", "قد يعالج إلى ألياف لصناعة ورق جديد.")],
                            "ideas": ("حوّلي الأوراق المستعملة من جهة واحدة إلى مسودة أو دفتر ملاحظات، أو اصنعي لوحة كولاج فنية.", "Reuse one-sided paper for drafts or a notebook, or create a paper collage."),
                            "impact": ("إعادة الاستخدام والفرز يساعدان على تقليل استهلاك الورق الجديد.", "Reuse and sorting help reduce demand for new paper.")},
                        "Plastic": {
                            "title": ("رحلة البلاستيك", "Plastic journey"),
                            "stages": [("🧴", "التعرّف", "التحقق من نوع البلاستيك ورمزه إن وُجد."), ("🧼", "التنظيف", "تفريغ العبوة وشطفها إذا سمحت تعليمات الجمع."), ("🧺", "الفرز والجمع", "وضعها في مسار البلاستيك المقبول محليًا."), ("🏭", "المعالجة", "تُفرز وتُعالج لتصبح مادة يمكن استخدامها في منتجات أخرى.")],
                            "ideas": ("أفكار مناسبة: أصيص نباتات من عبوة سليمة ونظيفة، أو مجسم توعوي يشرح الفرز. لا تستعملي عبوات المواد الكيميائية أو العبوات مجهولة المحتوى.", "Ideas include a planter from a clean, intact container or an educational sorting model. Never use chemical containers or containers with unknown contents."),
                            "impact": ("الفرز الصحيح يساعد على إبقاء بعض أنواع البلاستيك ضمن مسار الاسترجاع بدل رميها عشوائيًا.", "Correct sorting helps keep accepted plastics in recovery streams instead of being discarded improperly.")},
                        "Trash": {
                            "title": ("رحلة النفايات المختلطة", "Mixed waste journey"),
                            "stages": [("🗑️", "الملاحظة", "فحص ما إذا كانت تحتوي مواد قابلة للفصل."), ("🔎", "الفرز", "فصل المواد المقبولة محليًا عند الإمكان."), ("🚛", "الجمع", "اتباع نظام جمع النفايات في منطقتك."), ("🏙️", "المعالجة", "تُوجّه البقايا إلى مسار المعالجة المحلي.")],
                            "ideas": ("أنشئي لوحة فرز بألوان ورموز توضح أين توضع المواد المختلفة حسب نظام بلديتك.", "Create a sorting poster with colors and symbols based on your municipality's waste rules."),
                            "impact": ("الفرز قبل الرمي يساعد على تقليل اختلاط المواد القابلة للاسترجاع ببقية النفايات.", "Sorting before disposal helps prevent recoverable materials from mixing with general waste.")}
                    }
                    details = journey[CLASS_NAMES[vision_index]]
                    st.markdown("### 🧭 " + details["title"][0 if is_ar else 1])
                    st.write("من الصورة إلى الاستفادة: هذه رحلة تعليمية مبسطة، وقد تختلف طرق المعالجة حسب البلد ونوع المادة." if is_ar else "From image to recovery: this is a simplified educational journey; processes vary by location and material.")
                    stage_cols = st.columns(4)
                    for stage_col, stage in zip(stage_cols, details["stages"]):
                        with stage_col:
                            st.markdown(f'''<div class="eco-card" style="min-height:190px;text-align:center;padding:14px;">
                            <div style="font-size:42px">{stage[0]}</div><h3>{stage[1] if is_ar else {"التعرّف":"Identify","الفصل":"Separate","التسليم":"Hand over","المعالجة المختصة":"Specialist handling","الفرز":"Sort","الجمع":"Collect","التحلل":"Break down","الاستفادة":"Use","التجميع":"Bundle","إعادة المعالجة":"Reprocess","منتج جديد":"New product","الاستخدام من جديد":"Reuse","المعالجة":"Process","مادة مسترجعة":"Recovered material","إعادة الاستخدام":"Reuse","منتج ورقي جديد":"New paper product","التنظيف":"Clean","الفرز والجمع":"Sort & collect","الملاحظة":"Review","المعالجة":"Treatment","المعالجة المختصة":"Specialist handling"}.get(stage[1], stage[1])}</h3>
                            <p>{stage[2] if is_ar else stage[2]}</p></div>''', unsafe_allow_html=True)
                    st.markdown("### 🎨 " + ("أفكار إبداعية بالصور والخطوات" if is_ar else "Creative ideas and steps"))
                    st.info(details["ideas"][0 if is_ar else 1])
                    st.markdown("### 🌍 " + ("الأثر البيئي" if is_ar else "Environmental impact"))
                    st.success(details["impact"][0 if is_ar else 1])
                    st.caption("تنبيه: نتيجة الذكاء الاصطناعي تقديرية. لا تلمسي النفايات الخطرة أو المجهولة، واتبعي تعليمات الفرز المحلية." if is_ar else "Note: AI predictions are estimates. Do not handle hazardous or unknown waste; follow local sorting guidance.")
        except (UnidentifiedImageError, OSError, ValueError):
            st.error(t["image_error"])

with encyclopedia_tab:
    st.markdown("### 🧭 " + ("دليل بصري لأنواع النفايات" if is_ar else "A visual guide to waste types"))
    visual_items = [
        ("🔋", "البطاريات" if is_ar else "Batteries", "تُجمع منفصلة في نقاط مخصصة؛ لا تُفتح." if is_ar else "Collect separately at designated points; never open.", "#d9a441"),
        ("🍃", "العضوية" if is_ar else "Organic", "بقايا نباتية مناسبة يمكن تحويلها إلى سماد." if is_ar else "Suitable plant scraps can become compost.", "#5fc58c"),
        ("📦", "الكرتون" if is_ar else "Cardboard", "يُفضّل أن يكون نظيفًا وجافًا." if is_ar else "Keep it clean and dry.", "#c99a62"),
        ("🫙", "الزجاج" if is_ar else "Glass", "الأوعية السليمة فقط؛ تجنّبي المكسور." if is_ar else "Intact containers only; avoid broken glass.", "#6dc9c2"),
        ("🥫", "المعادن" if is_ar else "Metal", "العلب الفارغة والنظيفة قابلة للفرز." if is_ar else "Empty, clean cans can be sorted for recycling.", "#a9bdc9"),
        ("🧴", "البلاستيك" if is_ar else "Plastic", "تحققي من نوع البلاستيك وتعليمات الفرز." if is_ar else "Check the plastic type and local sorting guidance.", "#65a9db"),
    ]
    for row_start in range(0, len(visual_items), 3):
        visual_cols = st.columns(3)
        for vcol, item in zip(visual_cols, visual_items[row_start:row_start+3]):
            with vcol:
                st.markdown(f'<div class="eco-card" style="min-height:180px;text-align:center;"><div style="font-size:54px;">{item[0]}</div><h3>{item[1]}</h3><p>{item[2]}</p><div style="height:5px;background:{item[3]};border-radius:9px;"></div></div>', unsafe_allow_html=True)
    st.caption("هذه رسومات رمزية تعليمية وليست صورًا فوتوغرافية." if is_ar else "These are educational icon illustrations, not photographs.")

with creative_tab:
    st.markdown("### 🪄 " + ("حوّلي الفكرة إلى مشروع" if is_ar else "Turn an idea into a project"))
    creative_options = {
        ("حديقة من القوارير" if is_ar else "Bottle garden"): ("🪴", "قوارير نظيفة + نباتات صغيرة" if is_ar else "Clean bottles + small plants", ["اختاري قوارير سليمة ونظيفة.", "خططي لترتيبها قبل تثبيتها.", "اطلبي مساعدة شخص بالغ في القصّ والتثبيت.", "أضيفي التربة والنباتات."] if is_ar else ["Choose clean, intact bottles.", "Plan the layout before mounting.", "Ask an adult to help with cutting and mounting.", "Add soil and plants."]),
        ("منظّم من الكرتون" if is_ar else "Cardboard organizer"): ("📚", "علب كرتونية + ورق ملوّن" if is_ar else "Cardboard boxes + colored paper", ["اجمعي علبًا نظيفة وجافة.", "حددي أقسام المنظّم.", "اطلبي مساعدة شخص بالغ عند القص.", "ثبتي الأقسام وزيّنيها."] if is_ar else ["Collect clean, dry boxes.", "Plan the compartments.", "Ask an adult to help with cutting.", "Attach and decorate the compartments."]),
        ("لوحة فنّية بيئية" if is_ar else "Eco art panel"): ("🎨", "ورق وكرتون وأغطية نظيفة" if is_ar else "Clean paper, cardboard, and caps", ["اختاري مواد نظيفة وآمنة.", "ارسمي التصميم على قاعدة كرتونية.", "رتبي القطع قبل لصقها.", "أضيفي عنوانًا يشرح رسالة العمل."] if is_ar else ["Choose clean, safe materials.", "Sketch the design on cardboard.", "Arrange pieces before gluing.", "Add a title explaining the artwork."]),
    }
    chosen_idea = st.selectbox("اختاري فكرة" if is_ar else "Choose an idea", list(creative_options.keys()))
    idea_icon, idea_materials, idea_steps = creative_options[chosen_idea]
    st.markdown(f'<div class="hero" style="padding:22px;"><div style="font-size:76px;">{idea_icon}</div><h2 style="color:white;">{chosen_idea}</h2><p>{idea_materials}</p><div style="font-size:30px;">♻️　➜　✨　➜　🌱</div></div>', unsafe_allow_html=True)
    st.markdown("### " + ("خطوات العمل" if is_ar else "Project steps"))
    for step_no, idea_step in enumerate(idea_steps, 1):
        st.markdown(f'<div class="eco-card" style="min-height:0;padding:13px;"><b style="color:#7cf2c1;">{step_no}.</b>　{idea_step}</div>', unsafe_allow_html=True)
    st.warning("تجنّبي المواد الحادة أو الملوثة، وأي قصّ أو تثبيت يكون بمساعدة شخص بالغ." if is_ar else "Avoid sharp or contaminated materials. An adult should help with cutting or mounting.")

st.divider()


# -------------------- IMAGE RECOGNITION --------------------
st.markdown(f'<div class="section-title">{t["recognition"]}</div>', unsafe_allow_html=True)
st.write(t["recognition_intro"])
uploaded = st.file_uploader(t["upload"], type=["jpg","jpeg","png"], key="ecomind_upload")

if uploaded is not None:
    try:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="الصورة المرفوعة" if is_ar else "Uploaded image", width=420)
        if st.button(t["analyze"], use_container_width=True):
            model_file = find_model_path()
            if not model_file.is_file():
                st.error(t["missing"])
                st.info(t["missing_help"])
            else:
                try:
                    with st.spinner(t["loading"]):
                        session = load_model(str(model_file))
                        index, confidence = predict_waste(image, session)
                    label = ARABIC_NAMES[index] if is_ar else CLASS_NAMES[index]
                    st.success(f"{t['result']}: {label}")
                    st.metric(t["confidence"], f"{confidence*100:.1f}%")
                    st.caption(t["caution"])
                    advice_title, advice_text = ECO_ADVICE[CLASS_NAMES[index]]["ar" if is_ar else "en"]
                    st.markdown(f'<div class="section-title">{t["advice"]}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="eco-card"><h3>{advice_title}</h3><p>{advice_text}</p></div>',
                                unsafe_allow_html=True)
                except Exception as error:
                    st.error(f"{t['analysis_error']} {error}")
    except (UnidentifiedImageError, OSError, ValueError):
        st.error(t["image_error"])

st.divider()
st.markdown(f'<div class="section-title">{t["about"]}</div>', unsafe_allow_html=True)
st.write(t["about_text"])
st.info(t["offline"])

st.markdown(f"""<div style="text-align:center;padding:24px;background:linear-gradient(90deg,#102d25,#123b42);
border:1px solid #286b58;border-radius:18px;margin-top:20px;">
<h2 style="color:#79f2c0;">🌍 EcoMind AI</h2><p style="color:#d5fff0;">{t['footer']}</p>
<small style="color:#9dcbb9;">AI-powered environmental innovation project</small></div>""",
unsafe_allow_html=True)
