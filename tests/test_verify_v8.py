import unittest
from verify_v8 import close
class TestVerifyV8(unittest.TestCase):
    def test_close(self):
        self.assertTrue(close(1.0,1.0+1e-13))
        self.assertFalse(close(1.0,1.001))
if __name__=='__main__': unittest.main()
