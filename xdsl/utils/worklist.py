from dataclasses import dataclass, field
from typing import Generic

from typing_extensions import TypeVar

from xdsl.ir import Operation

_T = TypeVar("_T", default=Operation)


class _Missing:
    pass


@dataclass(eq=False)
class Worklist(Generic[_T]):
    _stack: list[_T | type[_Missing]] = field(
        default_factory=list[_T | type[_Missing]], init=False
    )
    """
    The list of items to iterate over, used as a last-in-first-out stack.
    Items are added and removed at the end of the list.
    Items that are `_Missing` are meant to be discarded, and are used to
    keep removal of items O(1).
    """

    _map: dict[_T, int] = field(default_factory=dict[_T, int], init=False)
    """
    The map of items to their index in the stack.
    It is used to check if an items is already in the stack, and to
    remove it in O(1).
    """

    def is_empty(self) -> bool:
        """Check if the worklist is empty."""
        while self._stack and self._stack[-1] is _Missing:
            self._stack.pop()
        return not bool(self._stack)

    def push(self, item: _T):
        """
        Push an item to the end of the worklist, if it is not already in it.
        """
        if item not in self._map:
            self._map[item] = len(self._stack)
            self._stack.append(item)

    def pop(self) -> _T | None:
        """Pop the item at the end of the worklist."""
        # All `_Missing` items at the end of the stack are discarded,
        # as they were removed previously.
        # We either return `None` if the stack is empty, or the last item
        # that is not `_Missing`.
        while self._stack:
            op = self._stack.pop()
            if op is not _Missing:
                del self._map[op]  # pyright: ignore
                return op  # pyright: ignore
        return None

    def remove(self, item: _T):
        """Remove an item from the worklist."""
        if item in self._map:
            index = self._map[item]
            self._stack[index] = _Missing
            del self._map[item]
