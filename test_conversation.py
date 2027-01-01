import runpy
import unittest

conversation = runpy.run_path("VL/llava/conversation.py")


class ConversationTests(unittest.TestCase):
    def test_round_trip(self):
        original = conversation["mm_default_conv"]
        chat = original.copy()
        chat.append_message(chat.roles[0], "hello")
        chat.append_message(chat.roles[1], "world")
        self.assertIn("Human: hello", chat.get_prompt())
        self.assertEqual(chat.to_gradio_chatbot(), [["hello", "world"]])
        self.assertEqual(len(original.messages), 0)
        self.assertEqual(chat.dict()["messages"], chat.messages)

    def test_multimodal_prompt(self):
        chat = conversation["mm_default_conv"].copy()
        chat.append_message(
            chat.roles[0], ("<image_placeholder> test", None, "default")
        )
        chat.append_message(chat.roles[1], None)
        prompt = chat.get_prompt()
        self.assertEqual(prompt.count("<image_placeholder>"), 1)
        self.assertTrue(prompt.endswith("Assistant:"))
