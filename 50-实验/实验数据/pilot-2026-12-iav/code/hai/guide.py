from dataclasses import replace
import re

from .schemas import Edit, Guide, Section


_HEADING = re.compile(r"^[ \t]{0,3}(#{1,6})[ \t]+([^\r\n]*)", re.MULTILINE)
_SECTION_NUMBER = re.compile(r"^[一二三四五六七八九十\d]+[、.．][ \t]*")
_NEWLINE = re.compile(r"\r\n|\n|\r")


def _heading_name(title: str) -> str:
    return _SECTION_NUMBER.sub("", title)


def _labels(sections: tuple[Section, ...]) -> tuple[str, ...]:
    for index, section in enumerate(sections):
        if section.level == 1 and "ToxiCN" in section.title:
            return ("有毒", "无毒")
        if section.level == 2 and _heading_name(section.title) == "类别定义":
            labels = []
            for child in sections[index + 1:]:
                if child.level <= section.level:
                    break
                if child.level == 4:
                    labels.append(child.title)
            return tuple(labels)
    return ()


def parse_guide(md: str, version_id: str) -> Guide:
    """Store each heading and its exact text up to the next heading."""
    headings = list(_HEADING.finditer(md))
    sections = []
    preamble_end = headings[0].start() if headings else len(md)
    if preamble_end:
        sections.append(Section("S0", "", 0, md[:preamble_end]))
    for index, heading in enumerate(headings, start=1):
        end = headings[index].start() if index < len(headings) else len(md)
        title = re.sub(r"[ \t]+#+[ \t]*$", "", heading[2]).strip()
        sections.append(Section(f"S{index}", title, len(heading[1]), md[heading.start():end]))
    parsed = tuple(sections)
    return Guide(version_id, None, parsed, _labels(parsed))


def render(guide: Guide) -> str:
    return "".join(section.text for section in guide.sections)


def delete_span(guide: Guide, exact_text: str, new_version: str) -> Guide:
    md = render(guide)
    if not exact_text:
        raise ValueError("Deletion text is empty")
    start = md.find(exact_text)
    if start < 0 or md.find(exact_text, start + 1) >= 0:
        raise ValueError("Deletion text must occur exactly once")
    updated = md[:start] + md[start + len(exact_text):]
    return replace(parse_guide(updated, new_version), parent=guide.version_id)


def apply_edit(guide: Guide, edit: Edit, new_version: str) -> Guide:
    sections = list(guide.sections)
    target_indexes = [
        index for index, section in enumerate(sections)
        if section.level and section.title == edit.target_title
    ]
    if not target_indexes:
        target_indexes = [
            index for index, section in enumerate(sections)
            if _heading_name(section.title) == "边界划分"
        ]
    if len(target_indexes) != 1:
        raise ValueError("Edit needs one matching target or 边界划分 section")
    index = target_indexes[0]
    target = sections[index]

    newline_match = _NEWLINE.search(target.text) or _NEWLINE.search(render(guide))
    newline = newline_match[0] if newline_match else "\n"
    text = target.text
    if not text.endswith(newline):
        text += newline
    if not text.endswith(newline * 2):
        text += newline
    text += edit.text
    if not text.endswith(newline):
        text += newline
    if index < len(sections) - 1 and not text.endswith(newline * 2):
        text += newline

    sections[index] = replace(target, text=text)
    return replace(guide, version_id=new_version, parent=guide.version_id, sections=tuple(sections))
