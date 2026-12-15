export type Lang = "ar" | "en";

export const strings = {
  ar: {
    app: "بيّنة", tagline: "مساعد المستندات: عربي وإنجليزي",
    dashboard: "لوحة البداية", chat: "المحادثة", documents: "المستندات", sources: "المصادر", workflow: "مسار التنفيذ",
    evaluation: "التقييم", settings: "الإعدادات",
    ask: "اسأل عن مستنداتك", placeholder: "مثال: من يتحمل مصاريف إصلاح المصعد؟", send: "اسأل",
    thinking: "جارٍ البحث والاستدلال…", citations: "الاستشهادات", evidence: "الأدلة",
    insufficient: "الأدلة غير كافية للإجابة.", grounding: "تغطية الادعاءات",
    unsupported: "ادعاءات غير مسندة", noDocuments: "لا توجد مستندات بعد.",
    loading: "جارٍ التحميل…", error: "حدث خطأ", empty: "لا يوجد شيء هنا بعد.",
    pages: "الصفحات", chunks: "المقاطع", ocr: "نص مستخرج بالـOCR",
    stage: "المرحلة", status: "الحالة", duration: "المدة", query: "السؤال",
    run: "التنفيذ", lang: "English",
    evaluationNote: "التقييم الكمي (Ragas وPromptfoo) في المرحلة العاشرة؛ هذه الصفحة تعرض قياسات التشغيل المتاحة الآن.",
    settingsNote: "الإعدادات تُقرأ من متغيرات البيئة على الخادم؛ هذه الصفحة تعرض حالتها الفعلية.",
  },
  en: {
    app: "Bayyina", tagline: "Document intelligence, Arabic and English",
    dashboard: "Overview", chat: "Chat", documents: "Documents", sources: "Sources", workflow: "Workflow",
    evaluation: "Evaluation", settings: "Settings",
    ask: "Ask your documents", placeholder: "e.g. Who pays for the elevator repair?", send: "Ask",
    thinking: "Retrieving and grounding…", citations: "Citations", evidence: "Evidence",
    insufficient: "The evidence is not sufficient to answer.", grounding: "Claim coverage",
    unsupported: "Unsupported claims", noDocuments: "No documents yet.",
    loading: "Loading…", error: "Something went wrong", empty: "Nothing here yet.",
    pages: "Pages", chunks: "Chunks", ocr: "OCR text",
    stage: "Stage", status: "Status", duration: "Duration", query: "Question",
    run: "Run", lang: "العربية",
    evaluationNote: "Quantitative evaluation (Ragas, Promptfoo) is phase 10; this page shows the operational measurements that exist today.",
    settingsNote: "Settings come from server environment variables; this page shows their actual state.",
  },
} as const;

export type Strings = { [K in keyof (typeof strings)["ar"]]: string };
