import unittest

from explicit_sections import section_starts


class SectionTests(unittest.TestCase):
    def test_line_headings_exclude_document_title_and_body(self):
        spans = ["文档标题", "一、选择干爽处", "这是解释。", "二、避开直射光", "这是建议。", "应用示例", "示例正文。"]
        self.assertEqual(section_starts(spans), [2, 4, 6])

    def test_flat_numbered_prose_is_distinct_from_unstructured_text(self):
        self.assertEqual(section_starts(["内容：如下：第一、甲。", "第二、乙。"]), [1, 2])
        self.assertEqual(section_starts(["一些做法。", "另一些内容。"]), [])
        self.assertEqual(section_starts(["一、甲", "三、乙"]), [])
        self.assertEqual(section_starts(["一、甲", "二、乙", "一、丙", "二、丁"]), [])
