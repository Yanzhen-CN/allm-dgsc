from pathlib import Path
import tempfile
import unittest
from exp_code.dynamic_revision.run import serve_resident


class CommandFailureTests(unittest.TestCase):
    def test_invalid_plan_returns_to_same_loaded_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            class Session:
                output=Path(tmp)
                chat=object()
                calls=0
                def cmdloop(self,intro):
                    self.calls+=1
                    if self.calls==1:raise ValueError('Invalid prospective plan')
            session=Session();model=session.chat
            serve_resident(session)
            self.assertIs(session.chat,model)
            self.assertEqual(session.calls,2)
            self.assertTrue(session.blocked)
            self.assertEqual(len(list(Path(tmp).glob('command-failure-*.json'))),1)


if __name__=='__main__':unittest.main()
