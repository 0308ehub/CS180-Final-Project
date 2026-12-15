"""Turn the report into a portable article. Open docs/index.html directly."""

import re
from pathlib import Path

from markdown_it import MarkdownIt

report = Path("REPORT.md").read_text()
intro, story = report.split("## ", 1)
md = MarkdownIt("commonmark", {"html": True}).enable("table")
lead = md.render(intro.split("\n", 1)[1].strip())
article = md.render("## " + story).replace('src="docs/', 'src="').replace('href="docs/', 'href="')
article = article.replace("<table>", '<div class="tablewrap"><table>').replace("</table>", "</table></div>")
slugs = iter(
    "idea data boxes masks quality shape live hands flicker four consolidation limits credits".split()
)
article = re.sub("<h2>", lambda _: f'<h2 id="{next(slugs)}">', article)


def figure(match):
    path, caption = match.groups()
    return (
        f'<figure><a href="{path}" title="View full size"><img loading="lazy" src="{path}" '
        f'alt="{caption}"></a><figcaption>{caption}</figcaption></figure>'
    )


def sources(path):
    alternate = path.replace(".mp4", ".webm")
    return f"""<source src="{path}" type='video/mp4; codecs="avc1.64001e"'><source src="{alternate}" type="video/webm">"""


def movie(match):
    path, caption = match.groups()
    poster = 'poster="replay/walk.jpg"' if path == "replay/walk.mp4" else ""
    return (
        f'<figure><video {poster} muted playsinline controls preload="metadata" aria-label="{caption}" '
        f'>{sources(path)}</video><figcaption>{caption} · <a href="{path}">Open film</a></figcaption></figure>'
    )


article = re.sub('<p><img src="([^"]+)" alt="([^"]*)" /></p>', figure, article)
article = re.sub('<p><a href="([^"]+.mp4)">([^<]+)</a></p>', movie, article)
start = article.index("<!-- replay -->")
end = article.index("<!-- end replay -->")
choices = re.findall('<a href="replay/(row[0-6].mp4)">([^<]+)</a>', article[start:end])
assert len(choices) == 7, choices
buttons = "".join(
    f'<button data-film="{file}" aria-pressed="{str(i == 6).lower()}">{label}</button>'
    for i, (file, label) in enumerate(choices)
)
player = f"""<figure><div class="media-tabs" aria-label="Replay version">{buttons}</div>
<video id="film" controls playsinline muted preload="metadata"
poster="replay/poster6.jpg" aria-label="Comparison of seven versions">{sources("replay/row6.mp4")}</video>
<figcaption>Switch versions to keep watching the same moment. The four-photo control shows silhouettes only.</figcaption></figure>"""
article = article[:start] + player + article[end:]
page = Path("eval/page.html").read_text().replace("{{intro}}", lead).replace("{{story}}", article)
Path("docs/index.html").write_text(page)
