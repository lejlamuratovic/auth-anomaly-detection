"""
Synthetic attack generation module.

Provides generators for realistic authentication attack scenarios:
- Password Spray: Many users, few IPs, low rate
- Credential Stuffing: Few users, many IPs, high rate
- Low-and-Slow: Stealthy, very low rate, long duration
"""

from .injector import inject_attacks, AttackInjector
from .base import AttackGenerator
from .password_spray import PasswordSprayGenerator
from .credential_stuffing import CredentialStuffingGenerator
from .low_and_slow import LowAndSlowGenerator

__all__ = [
    'inject_attacks',
    'AttackInjector',
    'AttackGenerator',
    'PasswordSprayGenerator',
    'CredentialStuffingGenerator',
    'LowAndSlowGenerator',
]
