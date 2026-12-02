"""mmengine 预测结果容器。

``ValLoop`` / ``TestLoop`` 内部会把 ``model.val_step`` 的返回值当成**样本列表**
（``outputs[-1]``），所以不能直接返回一个 batch 级 dict。
"""
from mmengine.structures import BaseDataElement


class RecogSample(BaseDataElement):
    """单条语音的识别结果。

    Attributes:
        pred_text (str): 解码文本
        gt_text (str): 参考文本
        key (str): 样本路径/ID
        loss (float): 该 batch 的 teacher-forced loss（验证/测试时附带）
    """

    def __str__(self) -> str:
        return (f'RecogSample(key={getattr(self, "key", "")!r}, '
                f'gt={getattr(self, "gt_text", "")!r}, '
                f'pred={getattr(self, "pred_text", "")!r})')
