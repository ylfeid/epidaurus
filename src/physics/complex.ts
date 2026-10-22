// Just enough complex arithmetic for impedances and reflection coefficients.

export interface Complex {
  re: number;
  im: number;
}

export const cx = (re: number, im = 0): Complex => ({ re, im });
export const add = (a: Complex, b: Complex) => cx(a.re + b.re, a.im + b.im);
export const sub = (a: Complex, b: Complex) => cx(a.re - b.re, a.im - b.im);
export const mul = (a: Complex, b: Complex) => cx(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
export const scale = (a: Complex, s: number) => cx(a.re * s, a.im * s);
export const abs = (a: Complex) => Math.hypot(a.re, a.im);
export const arg = (a: Complex) => Math.atan2(a.im, a.re);

export const div = (a: Complex, b: Complex) => {
  const d = b.re * b.re + b.im * b.im;
  return cx((a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d);
};

// Principal square root (non-negative real part).
export const sqrt = (a: Complex) => {
  const r = abs(a);
  const re = Math.sqrt((r + a.re) / 2);
  const im = Math.sign(a.im || 1) * Math.sqrt(Math.max((r - a.re) / 2, 0));
  return cx(re, im);
};

export const exp = (a: Complex) => scale(cx(Math.cos(a.im), Math.sin(a.im)), Math.exp(a.re));

// cot z = i(e^{2iz} + 1)/(e^{2iz} − 1)
export const cot = (z: Complex) => {
  const e = exp(mul(cx(0, 2), z));
  return mul(cx(0, 1), div(add(e, cx(1)), sub(e, cx(1))));
};
