import { useEffect, useState } from "react";
import { copy, type Lang } from "./i18n";
import { Demo } from "./components/Demo";
import "./styles.css";

function parentLang(): Lang | null {
  try {
    if (window.parent === window) return null;
    const value = window.parent.document.documentElement.dataset.lang;
    return value === "zh" || value === "en" ? value : null;
  } catch {
    return null;
  }
}

function readLang(): Lang {
  const fromParent = parentLang();
  if (fromParent) return fromParent;
  const saved = localStorage.getItem("imcrl-lang") || localStorage.getItem("emomanifold-lang");
  if (saved === "zh" || saved === "en") return saved;
  return "en";
}

function Embed({ lang }: { lang: Lang }) {
  useEffect(() => {
    const report = () => {
      const root = document.getElementById("root");
      const height = Math.ceil(root ? root.getBoundingClientRect().bottom : 0);
      if (height > 0) window.parent.postMessage({ source: "emomanifold", height }, "*");
    };
    report();
    const observer = new ResizeObserver(report);
    observer.observe(document.body);
    return () => observer.disconnect();
  }, [lang]);

  return (
    <div className="page embed">
      <Demo lang={lang} />
    </div>
  );
}

export function App() {
  const [lang, setLang] = useState<Lang>(readLang);

  useEffect(() => {
    localStorage.setItem("emomanifold-lang", lang);
    document.documentElement.lang = lang === "zh" ? "zh-Hans" : "en";
  }, [lang]);

  useEffect(() => {
    const fromParent = parentLang();
    if (!fromParent) return;
    const el = window.parent.document.documentElement;
    const sync = () => {
      const value = el.dataset.lang;
      if (value === "zh" || value === "en") setLang(value);
    };
    const observer = new MutationObserver(sync);
    observer.observe(el, { attributes: true, attributeFilter: ["data-lang"] });
    return () => observer.disconnect();
  }, []);

  const embed = new URLSearchParams(window.location.search).has("embed");
  const t = copy[lang];

  useEffect(() => {
    if (!embed && location.hash === "#robot") {
      document.getElementById("robot")?.scrollIntoView();
    }
  }, [embed]);

  if (embed) return <Embed lang={lang} />;

  return (
    <div className="page">
      <header className="top">
        <a className="brand" href="./">
          {t.brand}
        </a>
        <nav>
          <a href="#robot">{lang === "zh" ? "实机视频" : "Robot video"}</a>
          <a href="https://github.com/ecco589/emomanifold" target="_blank" rel="noopener noreferrer">{t.links.github}</a>
          <a href="https://arxiv.org/abs/2611.23932" target="_blank" rel="noopener noreferrer">arXiv</a>
          <button
            type="button"
            className="lang"
            onClick={() => setLang(lang === "en" ? "zh" : "en")}
          >
            {t.langSwitch}
          </button>
        </nav>
      </header>

      <section className="hero">
        <p className="kicker">{t.brand}</p>
        <h1>{t.paperTitle}</h1>
        {t.authors ? <p className="authors">{t.authors}</p> : null}
      </section>

      <Demo lang={lang} />

      <section className="robot-film" id="robot" aria-labelledby="film-heading">
        <div className="section-head">
          <h2 id="film-heading">{lang === "zh" ? "29 自由度机器人实机演示" : "Emo-H2A on a 29-DoF robot"}</h2>
        </div>
        <p>{lang === "zh"
          ? "同一句回复，五种驱动方法。观察机器人何时开始回应，以及表情如何随语义变化。"
          : "Compare five ways to animate the same reply. Watch when the face first responds and how its expression changes as the reply unfolds."}</p>
        <video controls playsInline preload="none" poster="./robot/emo-h2a.jpg" src="./robot/emo-h2a.mp4"
          aria-label={lang === "zh" ? "Emo-H2A 实机对照实验" : "Emo-H2A robot comparison"}>
          <a href="./robot/emo-h2a.mp4">Emo-H2A (MP4)</a>
        </video>
        <div className="film-cues">
          {([[52, "0:52", "Robot response", "实机回应"], [76, "1:16", "Five methods", "五种方法"], [90, "1:30", "Latency", "响应延迟"]] as const)
            .map(([seconds, clock, en, zh]) => (
              <button key={seconds} type="button" onClick={(event) => {
                const video = event.currentTarget.closest("section")?.querySelector("video");
                if (video) {
                  video.currentTime = seconds;
                  void video.play().catch(() => video.focus());
                }
              }}>{clock} {lang === "zh" ? zh : en}</button>
            ))}
        </div>
      </section>

      <section className="method">
        <div className="section-head">
          <h2>{t.methodTitle}</h2>
        </div>
        <figure>
          <img src="./fig/fig1.png" alt="EmoManifold system overview" />
          <figcaption>{t.methodCaption}</figcaption>
        </figure>
      </section>

      <section className="abstract">
        <h2>{t.abstractTitle}</h2>
        <p>{t.abstract}</p>
      </section>

      <footer>
        <p><a href="https://github.com/ecco589/emomanifold">GitHub</a> · <a href="https://arxiv.org/abs/2611.23932">arXiv:2611.23932</a> · <a href="./robot/emo-h2a.mp4">{lang === "zh" ? "实机视频" : "Robot video"} (MP4)</a></p>
      </footer>
    </div>
  );
}
