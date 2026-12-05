import numpy as np
import pandas as pd


def bond_price(face: float, coupon_rate: float, ytm: float, years: float, freq: int = 2) -> float:
    if years <= 0:
        return float(face)
    c = (face * coupon_rate) / freq
    n = int(round(years * freq))
    r = ytm / freq
    if abs(r) < 1e-12:
        return c * n + face
    pv_coupons = c * (1.0 - (1.0 + r) ** (-n)) / r
    pv_face = face / ((1.0 + r) ** n)
    return float(pv_coupons + pv_face)


def macaulay_duration(face: float, coupon_rate: float, ytm: float, years: float, freq: int = 2) -> float:
    if years <= 0:
        return 0.0
    c = (face * coupon_rate) / freq
    n = int(round(years * freq))
    r = ytm / freq
    price = bond_price(face, coupon_rate, ytm, years, freq)
    weighted_pv = 0.0
    for t in range(1, n + 1):
        cf = c if t < n else c + face
        pv_cf = cf / ((1.0 + r) ** t)
        weighted_pv += (t / freq) * pv_cf
    return float(weighted_pv / price)


def modified_duration(face: float, coupon_rate: float, ytm: float, years: float, freq: int = 2) -> float:
    if years <= 0:
        return 0.0
    mac_d = macaulay_duration(face, coupon_rate, ytm, years, freq)
    return float(mac_d / (1.0 + ytm / freq))


def convexity(face: float, coupon_rate: float, ytm: float, years: float, freq: int = 2) -> float:
    if years <= 0:
        return 0.0
    c = (face * coupon_rate) / freq
    n = int(round(years * freq))
    r = ytm / freq
    price = bond_price(face, coupon_rate, ytm, years, freq)
    conv_sum = 0.0
    for t in range(1, n + 1):
        cf = c if t < n else c + face
        pv_cf = cf / ((1.0 + r) ** t)
        conv_sum += t * (t + 1) * pv_cf
    return float(conv_sum / (price * (freq ** 2) * ((1.0 + r) ** 2)))


def dv01(face: float, coupon_rate: float, ytm: float, years: float, freq: int = 2) -> float:
    mod_d = modified_duration(face, coupon_rate, ytm, years, freq)
    price = bond_price(face, coupon_rate, ytm, years, freq)
    return float((mod_d * price) / 10000.0)


if __name__ == "__main__":
    test_bonds = [
        ("7.26% GOI 2033", 100.0, 0.0726, 0.0735, 9.0, 2),
        ("91-day T-Bill", 100.0, 0.0, 0.0650, 0.25, 2),
        ("8.5% AAA Corp 2027", 100.0, 0.0850, 0.0820, 3.0, 2),
    ]
    for name, face, cp, ytm, yrs, freq in test_bonds:
        p = bond_price(face, cp, ytm, yrs, freq)
        mac = macaulay_duration(face, cp, ytm, yrs, freq)
        mod = modified_duration(face, cp, ytm, yrs, freq)
        conv = convexity(face, cp, ytm, yrs, freq)
        d01 = dv01(face, cp, ytm, yrs, freq)
        print(f"{name}: Price={p:.4f}, MacD={mac:.4f}, ModD={mod:.4f}, Conv={conv:.4f}, DV01={d01:.4f}")