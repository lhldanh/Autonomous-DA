from __future__ import annotations

import pytest

from dataworker.tools.masking import PLACEHOLDER, Masker


@pytest.mark.parametrize(
    "name",
    ["email", "customer_email", "Phone", "cpf", "billing_address", "first_name", "birth_date",
     "api_key", "password_hash", "CustomerName"],
)  # fmt: skip
def test_sensitive_column_names(name: str) -> None:
    assert Masker().column_is_sensitive(name)


@pytest.mark.parametrize(
    "name",
    ["order_id", "product_name", "customer_city", "price", "status", "zip_code_prefix", "tokens_n"],
)
def test_ordinary_columns_are_kept(name: str) -> None:
    assert not Masker().column_is_sensitive(name)


def test_values_and_rows() -> None:
    m = Masker(extra_columns=["Nickname"])
    assert m.mask_value("nickname", "zed") == PLACEHOLDER
    assert m.mask_value("note", "mail me at a.b@c.io or 123.456.789-09") == (
        f"mail me at {PLACEHOLDER} or {PLACEHOLDER}"
    )
    assert m.mask_value("note", "pay 4111 1111 1111 1111 now") == f"pay {PLACEHOLDER} now"
    assert m.mask_value("n", 5) == 5 and m.mask_value("email", None) is None
    assert m.mask_rows(["email", "n"], [["a@b.com", 1]]) == [[PLACEHOLDER, 1]]
    assert m.masked_columns(["id", "email"]) == ["email"]
    assert m.mask_value("ts", "2017-10-02 10:56:33") == "2017-10-02 10:56:33"
