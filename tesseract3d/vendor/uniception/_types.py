"""Substituto do jaxtyping, usado só em anotações de tipo: Float[Tensor, "..."] vira Tensor."""


class _Annotated:
    def __getitem__(self, item):
        return item[0] if isinstance(item, tuple) else item


Float = _Annotated()
