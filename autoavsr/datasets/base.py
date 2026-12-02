"""轻量 ``BaseTransform``（mmengine 0.10 没有自带，mmcv 里才有）。

只保留我们需要的语义：构造时按 kwargs 设属性、``__call__`` 转发到
``transform(results)``，并把 ``type`` 关键字吃掉（配置里写成
``dict(type='RandomCrop', size=88)`` 时 ``type`` 已由 registry 消费）。
"""


class BaseTransform:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            if key == 'type':
                continue
            setattr(self, key, value)

    def transform(self, results: dict) -> dict:
        raise NotImplementedError

    def __call__(self, results: dict) -> dict:
        return self.transform(results)

    def __repr__(self) -> str:
        attrs = ', '.join(f'{k}={v!r}' for k, v in self.__dict__.items())
        return f'{self.__class__.__name__}({attrs})'
