"""API-key authentication, principals, and custom authenticators."""

from __future__ import annotations

import sys
import types
import unittest

from raglight.models import And, Eq
from raglight.server.auth import (
    ApiKeyAuthenticator,
    Principal,
    build_authenticator,
)
from raglight.server.settings import ServerSettings


def settings(**auth):
    return ServerSettings.from_mapping({"auth": auth}, env={})


KEYS = settings(
    api_keys=[
        {"name": "acme", "key": "acme-key", "scope": {"tenant": "acme"}},
        {"name": "ops", "key": "ops-key", "roles": ["admin"]},
    ]
)


class ApiKeyAuthenticatorTests(unittest.TestCase):
    def test_bearer_and_header_keys_resolve_to_their_principal(self):
        authenticator = ApiKeyAuthenticator(KEYS)

        for headers in (
            {"authorization": "Bearer acme-key"},
            {"authorization": "bearer   acme-key "},
            {"x-api-key": "acme-key"},
        ):
            with self.subTest(headers=headers):
                principal = authenticator.authenticate(headers)
                self.assertEqual("acme", principal.name)
                self.assertEqual({"tenant": "acme"}, dict(principal.scope))

    def test_unknown_or_missing_keys_are_rejected(self):
        authenticator = ApiKeyAuthenticator(KEYS)

        self.assertIsNone(authenticator.authenticate({}))
        self.assertIsNone(authenticator.authenticate({"x-api-key": "nope"}))
        self.assertIsNone(authenticator.authenticate({"authorization": "Basic x"}))

    def test_anonymous_access_is_opt_in_and_query_only(self):
        anonymous = ApiKeyAuthenticator(settings(allow_anonymous=True)).authenticate({})

        self.assertEqual("anonymous", anonymous.name)
        self.assertTrue(anonymous.can("query"))
        self.assertFalse(anonymous.can("ingest"))


class PrincipalTests(unittest.TestCase):
    def test_scope_becomes_an_equality_filter(self):
        self.assertIsNone(Principal("p").retrieval_filter())
        self.assertEqual(
            Eq("tenant", "acme"), Principal("p", {"tenant": "acme"}).retrieval_filter()
        )
        self.assertEqual(
            And(Eq("team", "x"), Eq("tenant", "acme")),
            Principal("p", {"tenant": "acme", "team": "x"}).retrieval_filter(),
        )

    def test_admin_implies_every_role(self):
        admin = Principal("a", roles=frozenset({"admin"}))
        self.assertTrue(admin.can("query") and admin.can("ingest"))
        self.assertFalse(Principal("q").can("ingest"))

    def test_callers_with_the_same_scope_share_a_namespace(self):
        first = Principal("a", {"tenant": "acme"})
        second = Principal("b", {"tenant": "acme"})
        other = Principal("c", {"tenant": "globex"})

        self.assertEqual(first.namespace, second.namespace)
        self.assertNotEqual(first.namespace, other.namespace)
        self.assertEqual("shared", Principal("d").namespace)
        self.assertRegex(first.namespace, r"^[0-9a-f]{16}$")


class BuildAuthenticatorTests(unittest.TestCase):
    def test_a_server_without_any_way_to_authenticate_refuses_to_start(self):
        with self.assertRaisesRegex(ValueError, "allow_anonymous"):
            build_authenticator(settings())

    def test_a_custom_authenticator_factory_is_loaded_by_reference(self):
        module = types.ModuleType("custom_auth_for_tests")

        class HeaderAuthenticator:
            def __init__(self, server_settings):
                self.settings = server_settings

            def authenticate(self, headers):
                user = headers.get("x-user")
                return Principal(user, {"tenant": user}) if user else None

        module.factory = HeaderAuthenticator
        module.broken = lambda server_settings: object()
        sys.modules["custom_auth_for_tests"] = module
        self.addCleanup(sys.modules.pop, "custom_auth_for_tests")

        authenticator = build_authenticator(
            settings(authenticator="custom_auth_for_tests:factory")
        )
        self.assertEqual("bob", authenticator.authenticate({"x-user": "bob"}).name)
        with self.assertRaisesRegex(TypeError, "authenticate"):
            build_authenticator(settings(authenticator="custom_auth_for_tests:broken"))


if __name__ == "__main__":
    unittest.main()
