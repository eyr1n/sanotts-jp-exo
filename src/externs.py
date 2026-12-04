from exo.core.extern import Extern, _EErr


class _Fabsf(Extern):
    def __init__(self):
        super().__init__("fabsf")

    def typecheck(self, args):
        if len(args) != 1:
            raise _EErr(f"expected 1 argument, got {len(args)}")

        atyp = args[0].type
        if not atyp.is_real_scalar():
            raise _EErr(
                f"expected argument 1 to be a real scalar value, but got type {atyp}"
            )
        return atyp

    def globl(self, prim_type):
        return "#include <math.h>"

    def compile(self, args, prim_type):
        return f"fabsf(({prim_type})({args[0]}))"


fabsf = _Fabsf()


class _Sqrtf(Extern):
    def __init__(self):
        super().__init__("sqrtf")

    def typecheck(self, args):
        if len(args) != 1:
            raise _EErr(f"expected 1 argument, got {len(args)}")

        atyp = args[0].type
        if not atyp.is_real_scalar():
            raise _EErr(
                f"expected argument 1 to be a real scalar value, but got type {atyp}"
            )
        return atyp

    def globl(self, prim_type):
        return "#include <math.h>"

    def compile(self, args, prim_type):
        return f"sqrtf(({prim_type})({args[0]}))"


sqrtf = _Sqrtf()


class _Lrintf(Extern):
    def __init__(self):
        super().__init__("lrintf")

    def typecheck(self, args):
        if len(args) != 1:
            raise _EErr(f"expected 1 argument, got {len(args)}")

        atyp = args[0].type
        if not atyp.is_real_scalar():
            raise _EErr(
                f"expected argument 1 to be a real scalar value, but got type {atyp}"
            )
        return atyp

    def globl(self, prim_type):
        return """static inline int32_t _lrintf(float x) {
    int32_t r;
    __asm__("round.s %0, %1, 0" : "=a"(r) : "f"(x));
    return r;
}
"""

    def compile(self, args, prim_type):
        return f"_lrintf(({prim_type})({args[0]}))"


lrintf = _Lrintf()


class _Clamps(Extern):
    def __init__(self):
        super().__init__("clamps")

    def typecheck(self, args):
        if len(args) != 1:
            raise _EErr(f"expected 1 argument, got {len(args)}")

        atyp = args[0].type
        if not atyp.is_real_scalar():
            raise _EErr(
                f"expected argument 1 to be a real scalar value, but got type {atyp}"
            )
        return atyp

    def globl(self, prim_type):
        return """static inline int32_t _clamps(int32_t x) {
    int32_t r;
    __asm__("clamps %0, %1, 7" : "=a"(r) : "a"(x));
    return r;
}
"""

    def compile(self, args, prim_type):
        return f"_clamps(({prim_type})({args[0]}))"


clamps = _Clamps()


class _Erff(Extern):
    def __init__(self):
        super().__init__("erff")

    def typecheck(self, args):
        if len(args) != 1:
            raise _EErr(f"expected 1 argument, got {len(args)}")

        atyp = args[0].type
        if not atyp.is_real_scalar():
            raise _EErr(
                f"expected argument 1 to be a real scalar value, but got type {atyp}"
            )
        return atyp

    def globl(self, prim_type):
        return """#include <math.h>
static inline float _erff(float x) {
    const float a1 = 0.0705230784f;
    const float a2 = 0.0422820123f;
    const float a3 = 0.0092705272f;
    const float a4 = 0.0001520143f;
    const float a5 = 0.0002765672f;
    const float a6 = 0.0000430638f;
    const float a = fabsf(x);
    const float r = 1.0f + a * (a1 + a * (a2 + a * (a3 + a * (a4 + a * (a5 + a * a6)))));
    const float s = r * r;
    const float t = s * s;
    const float u = t * t;
    const float v = u * u;
    return copysignf(1.0f - 1.0f / v, x);
}
"""

    def compile(self, args, prim_type):
        return f"_erff(({prim_type})({args[0]}))"


erff = _Erff()
