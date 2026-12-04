from unittest.mock import MagicMock

import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# get_report_dataframe — happy path
# ---------------------------------------------------------------------------


def test_get_report_dataframe_returns_dataframe(fb, base_params, mocker):
    """Normal report with data returns a populated DataFrame."""
    raw = [
        {
            "impressions": "1000",
            "clicks": "50",
            "spend": "20.5",
            "date_start": "2024-01-01",
            "date_stop": "2024-01-01",
            "account_id": "123",
        },
        {
            "impressions": "2000",
            "clicks": "80",
            "spend": "35.0",
            "date_start": "2024-01-02",
            "date_stop": "2024-01-02",
            "account_id": "123",
        },
    ]
    mocker.patch.object(fb, "get_report", return_value=raw)
    df = fb.get_report_dataframe(base_params)

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    assert "impressions" in df.columns


def test_get_report_dataframe_empty_report_returns_empty_df(fb, base_params, mocker):
    """Empty list from API returns empty DataFrame with expected columns."""
    mocker.patch.object(fb, "get_report", return_value=[])
    df = fb.get_report_dataframe(base_params)

    assert isinstance(df, pd.DataFrame)
    assert df.empty
    for col in base_params["fields"]:
        assert col in df.columns


# -------------------------


def test_get_report_dataframe_raises_on_invalid_report_type(fb, base_params, mocker):
    """If get_report returns a non-list, ValueError is raised."""
    mocker.patch.object(fb, "get_report", return_value="not a list")
    with pytest.raises(ValueError, match="Bad data"):
        fb.get_report_dataframe(base_params)


def test_get_report_dataframe_raises_on_list_of_non_dicts(fb, base_params, mocker):
    """List containing non-dict elements triggers ValueError."""
    mocker.patch.object(fb, "get_report", return_value=["string", 42])
    with pytest.raises(ValueError, match="Bad data"):
        fb.get_report_dataframe(base_params)


def test_get_report_dataframe_raises_on_none_report(fb, base_params, mocker):
    """None returned by get_report triggers ValueError."""
    mocker.patch.object(fb, "get_report", return_value=None)
    with pytest.raises(ValueError, match="Bad data"):
        fb.get_report_dataframe(base_params)


# ---------------------------------------------------------------------------
# get_report_dataframe — actions expansion
# ---------------------------------------------------------------------------


def test_get_report_dataframe_expands_actions(fb, base_params, mocker):
    """Rows with an 'actions' list get flattened into _action_* columns."""
    raw = [
        {
            "impressions": "500",
            "date_start": "2024-01-01",
            "date_stop": "2024-01-01",
            "account_id": "123",
            "actions": [
                {"action_type": "link_click", "value": "10"},
                {"action_type": "purchase", "value": "2"},
            ],
        }
    ]
    mocker.patch.object(fb, "get_report", return_value=raw)
    df = fb.get_report_dataframe(base_params)

    assert "_action_link_click" in df.columns
    assert "_action_purchase" in df.columns
    assert df["_action_link_click"].iloc[0] == "10"
    assert df["_action_purchase"].iloc[0] == "2"


def test_get_report_dataframe_missing_action_returns_zero(fb, base_params, mocker):
    """Rows missing a given action_type get 0 in the expanded column."""
    raw = [
        {
            "impressions": "100",
            "date_start": "2024-01-01",
            "date_stop": "2024-01-01",
            "account_id": "123",
            "actions": [{"action_type": "link_click", "value": "5"}],
        },
        {
            "impressions": "200",
            "date_start": "2024-01-02",
            "date_stop": "2024-01-02",
            "account_id": "123",
            "actions": [],
        },
    ]
    mocker.patch.object(fb, "get_report", return_value=raw)
    df = fb.get_report_dataframe(base_params)

    assert df["_action_link_click"].iloc[1] == 0


def test_get_report_dataframe_no_duplicate_action_columns(fb, base_params, mocker):
    """Duplicate action_type values across rows don't create duplicate columns."""
    raw = [
        {
            "impressions": "100",
            "date_start": "2024-01-01",
            "date_stop": "2024-01-01",
            "account_id": "123",
            "actions": [{"action_type": "purchase", "value": "1"}],
        },
        {
            "impressions": "200",
            "date_start": "2024-01-02",
            "date_stop": "2024-01-02",
            "account_id": "123",
            "actions": [{"action_type": "purchase", "value": "3"}],
        },
    ]
    mocker.patch.object(fb, "get_report", return_value=raw)
    df = fb.get_report_dataframe(base_params)

    assert df.columns.tolist().count("_action_purchase") == 1


def test_get_report_dataframe_keeps_colliding_action_types(fb, base_params, mocker):
    """The same action_type in two lists keeps both values.

    The first list keeps the legacy _action_{type} name; the second gets
    _action_{column}__{type} instead of being dropped.
    """
    raw = [
        {
            "impressions": "100",
            "date_start": "2024-01-01",
            "date_stop": "2024-01-01",
            "account_id": "123",
            "actions": [
                {"action_type": "link_click", "value": "40"},
                {"action_type": "video_view", "value": "500"},
            ],
            "video_avg_time_watched_actions": [
                {"action_type": "video_view", "value": "6"}
            ],
            "cost_per_action_type": [{"action_type": "link_click", "value": "2.5"}],
        }
    ]
    mocker.patch.object(fb, "get_report", return_value=raw)
    df = fb.get_report_dataframe(base_params)

    row = df.iloc[0]
    assert row["_action_link_click"] == "40"
    assert row["_action_video_view"] == "500"
    assert row["_action_video_avg_time_watched_actions__video_view"] == "6"
    assert row["_action_cost_per_action_type__link_click"] == "2.5"


def test_get_report_dataframe_without_collisions_adds_no_new_columns(
    fb, base_params, mocker
):
    """Reports without repeated action_types keep exactly the legacy columns."""
    raw = [
        {
            "impressions": "100",
            "date_start": "2024-01-01",
            "date_stop": "2024-01-01",
            "account_id": "123",
            "actions": [{"action_type": "link_click", "value": "40"}],
            "outbound_clicks": [{"action_type": "outbound_click", "value": "30"}],
        }
    ]
    mocker.patch.object(fb, "get_report", return_value=raw)
    df = fb.get_report_dataframe(base_params)

    action_columns = sorted(c for c in df.columns if c.startswith("_action_"))
    assert action_columns == ["_action_link_click", "_action_outbound_click"]


# ---------------------------------------------------------------------------
# get_report_dataframe — multiple accounts
# ---------------------------------------------------------------------------


def test_get_report_dataframe_multiple_accounts_concatenates(fb, base_params, mocker):
    """Passing a list of accounts concatenates results into a single DataFrame."""
    raw = [
        {
            "impressions": "100",
            "date_start": "2024-01-01",
            "date_stop": "2024-01-01",
            "account_id": "111",
        }
    ]
    mocker.patch.object(fb, "get_report", return_value=raw)

    df = fb.get_report_dataframe(base_params, id_account=["111", "222"])

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2


# ---------------------------------------------------------------------------
# get_report — async job polling
# ---------------------------------------------------------------------------


def _make_async_job(status_sequence, records=None):
    """Build a mock async job that cycles through status_sequence on api_get()."""
    job = MagicMock()
    status_iter = iter(status_sequence)

    def fake_api_get():
        return {"async_status": next(status_iter)}

    job.api_get.side_effect = fake_api_get

    if records is not None:
        mock_records = []
        for r in records:
            rec = MagicMock()
            rec.export_all_data.return_value = r
            mock_records.append(rec)
        job.get_result.return_value = mock_records

    return job


def test_get_report_returns_records_on_job_completed(fb, mocker):
    """get_report polls until Job Completed and returns exported records."""
    records = [{"impressions": "500", "spend": "10"}]
    async_job = _make_async_job(["Job Running", "Job Completed"], records=records)

    mock_account = MagicMock()
    mock_account.get_insights.return_value = async_job
    mocker.patch("d2b_data.Facebook_Marketing.AdAccount", return_value=mock_account)
    mocker.patch("time.sleep")

    result = fb.get_report({}, "act_123")

    assert result == [{"impressions": "500", "spend": "10"}]


def test_get_report_skips_record_that_fails_to_export(fb, mocker):
    """A record that fails export_all_data is skipped instead of breaking the run."""
    good = MagicMock()
    good.export_all_data.return_value = {"spend": "10"}
    bad = MagicMock()
    bad.export_all_data.side_effect = ValueError("bad record")
    async_job = MagicMock()
    async_job.api_get.return_value = {"async_status": "Job Completed"}
    async_job.get_result.return_value = [bad, good]

    mock_account = MagicMock()
    mock_account.get_insights.return_value = async_job
    mocker.patch("d2b_data.Facebook_Marketing.AdAccount", return_value=mock_account)
    mocker.patch("time.sleep")

    assert fb.get_report({}, "act_123") == [{"spend": "10"}]


def test_get_report_downloads_result_in_large_pages(fb, mocker):
    """Results are paged with page_size rows instead of Meta's default of 25."""
    async_job = _make_async_job(["Job Completed", "Job Completed"], records=[])

    mock_account = MagicMock()
    mock_account.get_insights.return_value = async_job
    mocker.patch("d2b_data.Facebook_Marketing.AdAccount", return_value=mock_account)
    mocker.patch("time.sleep")

    fb.get_report({}, "act_123")
    fb.get_report({}, "act_123", page_size=1000)

    assert async_job.get_result.call_args_list[0].kwargs == {"params": {"limit": 500}}
    assert async_job.get_result.call_args_list[1].kwargs == {"params": {"limit": 1000}}


def test_get_report_raises_on_job_failed(fb, mocker):
    """get_report raises Exception when job status is Job Failed."""
    async_job = _make_async_job(["Job Failed"])

    mock_account = MagicMock()
    mock_account.get_insights.return_value = async_job
    mocker.patch("d2b_data.Facebook_Marketing.AdAccount", return_value=mock_account)
    mocker.patch("time.sleep")

    with pytest.raises(Exception, match="Job falló"):
        fb.get_report({}, "act_123")


def test_get_report_raises_timeout_when_job_never_completes(fb, mocker):
    """get_report raises TimeoutError after 60 polling attempts."""
    async_job = _make_async_job(["Job Running"] * 61)

    mock_account = MagicMock()
    mock_account.get_insights.return_value = async_job
    mocker.patch("d2b_data.Facebook_Marketing.AdAccount", return_value=mock_account)
    mocker.patch("time.sleep")

    with pytest.raises(TimeoutError):
        fb.get_report({}, "act_123")


def test_get_report_returns_empty_list_when_result_is_none(fb, mocker):
    """get_report returns [] when get_result() is None (empty report)."""
    async_job = _make_async_job(["Job Completed"])
    async_job.get_result.return_value = None

    mock_account = MagicMock()
    mock_account.get_insights.return_value = async_job
    mocker.patch("d2b_data.Facebook_Marketing.AdAccount", return_value=mock_account)
    mocker.patch("time.sleep")

    result = fb.get_report({}, "act_123")
    assert result == []


def test_get_report_raises_on_critical_facebook_error(fb, mocker):
    """FacebookRequestError with subcode 99 raises immediately without retrying."""
    from facebook_business.exceptions import FacebookRequestError

    # Build a real FacebookRequestError instance so isinstance() triggers correctly.
    body = '{"error": {"code": 100, "error_subcode": 99, "message": "Auth error", "type": "OAuthException"}}'
    error = FacebookRequestError(
        message="Auth error",
        request_context={},
        http_status=500,
        http_headers={},
        body=body,
    )

    mock_account = MagicMock()
    mock_account.get_insights.side_effect = error
    mocker.patch("d2b_data.Facebook_Marketing.AdAccount", return_value=mock_account)
    mocker.patch("time.sleep")

    with pytest.raises(Exception, match="subcode 99"):
        fb.get_report({}, "act_123")


# ---------------------------------------------------------------------------
# _log_meta_usage
# ---------------------------------------------------------------------------


def _meta_response(headers):
    import requests

    response = requests.Response()
    response.status_code = 200
    response.url = (
        "https://graph.facebook.com/v25.0/act_123/insights"
        "?access_token=SECRET_TOKEN&appsecret_proof=SECRET_PROOF"
    )
    response.headers.update(headers)
    response.request = requests.Request("POST", response.url).prepare()
    return response


def test_init_registers_usage_hook(mocker):
    """The usage logger is attached to the SDK's requests session."""
    api = MagicMock()
    api._session.requests.hooks = {"response": []}
    mocker.patch("facebook_business.api.FacebookAdsApi.init", return_value=api)
    from d2b_data.Facebook_Marketing import Facebook_Marketing

    fb = Facebook_Marketing("app", "secret", "token")

    assert api._session.requests.hooks["response"] == [fb._log_meta_usage]


def test_deprecated_verbose_logger_keyword_still_works(mocker):
    """Functions still passing verbose_logger= keep working during the migration."""
    api = MagicMock()
    api._session.requests.hooks = {"response": []}
    mocker.patch("facebook_business.api.FacebookAdsApi.init", return_value=api)
    from d2b_data.Facebook_Marketing import Facebook_Marketing

    old_logger = MagicMock()
    with pytest.warns(DeprecationWarning, match="Facebook_Marketing"):
        fb = Facebook_Marketing("app", "secret", "token", verbose_logger=old_logger)

    assert fb.logger is old_logger
    old_logger.log.assert_called()


def test_positional_arguments_keep_their_order(mocker):
    """logger stays in the slot verbose_logger had, so api_version is still 8th."""
    api = MagicMock()
    api._session.requests.hooks = {"response": []}
    init = mocker.patch("facebook_business.api.FacebookAdsApi.init", return_value=api)
    from d2b_data.Facebook_Marketing import Facebook_Marketing

    custom = MagicMock()
    fb = Facebook_Marketing("app", "secret", "token", "123", False, custom, "v99.0")

    assert fb.logger is custom
    assert init.call_args.kwargs["api_version"] == "v99.0"


def test_log_meta_usage_logs_headers_without_query_string(fb):
    """Usage headers are logged with the path only, never the token in the query."""
    fb.logger = MagicMock(workflow_name="el-facebook | D2B-axonpharma")
    throttle = '{"app_id_util_pct":87.5,"acc_id_util_pct":3,"ads_api_access_tier":"standard_access"}'
    response = _meta_response(
        {
            "X-FB-Ads-Insights-Throttle": throttle,
            "X-Business-Use-Case-Usage": '{"111":[{"call_count":4}]}',
        }
    )

    fb._log_meta_usage(response)

    msg = fb.logger.log.call_args.args[0]
    assert "el-facebook | D2B-axonpharma" in msg
    assert "POST /v25.0/act_123/insights" in msg
    assert f"insights_throttle={throttle}" in msg
    assert 'business_use_case={"111":[{"call_count":4}]}' in msg
    assert "SECRET" not in msg


def test_log_meta_usage_skips_responses_without_usage_headers(fb):
    fb.logger = MagicMock()
    fb._log_meta_usage(_meta_response({"Content-Type": "application/json"}))
    fb.logger.log.assert_not_called()


def test_log_meta_usage_never_raises(fb):
    """A broken response must not break the Meta call that triggered the hook."""
    fb.logger = MagicMock()
    fb._log_meta_usage(object())
    fb.logger.log.assert_not_called()


# ---------------------------------------------------------------------------
# _split_text
# ---------------------------------------------------------------------------


def test_split_text_returns_value_for_matching_action(fb):
    actions = [{"action_type": "purchase", "value": "5"}]
    assert fb._split_text(actions, "purchase") == "5"


def test_split_text_returns_zero_for_missing_action(fb):
    actions = [{"action_type": "link_click", "value": "3"}]
    assert fb._split_text(actions, "purchase") == 0


def test_split_text_returns_zero_for_non_list(fb):
    assert fb._split_text(None, "purchase") == 0
    assert fb._split_text("not_a_list", "purchase") == 0
    assert fb._split_text(0, "purchase") == 0


# ---------------------------------------------------------------------------
# _unique_actions
# ---------------------------------------------------------------------------


def test_unique_actions_extracts_action_types(fb):
    df = pd.DataFrame(
        {
            "spend": ["10", "20"],
            "actions": [
                [{"action_type": "purchase", "value": "1"}],
                [
                    {"action_type": "purchase", "value": "2"},
                    {"action_type": "link_click", "value": "8"},
                ],
            ],
        }
    )
    result = fb._unique_actions(df)
    assert "actions" in result
    assert result["actions"] == {"purchase", "link_click"}


def test_unique_actions_ignores_non_list_columns(fb):
    df = pd.DataFrame({"spend": ["10", "20"], "clicks": ["5", "8"]})
    result = fb._unique_actions(df)
    assert result == {}


# ---------------------------------------------------------------------------
# get_ads_creatives
# ---------------------------------------------------------------------------


def _make_ad(data):
    ad = MagicMock()
    ad.export_all_data.return_value = data
    return ad


VIDEO_AD = {
    "id": "111",
    "name": "Video ad",
    "effective_status": "ACTIVE",
    "updated_time": "2026-11-01T10:00:00-0300",
    "creative": {
        "id": "c111",
        "object_type": "VIDEO",
        "thumbnail_url": "https://scontent.fbcdn.net/v.jpg?oe=6AF22B6A",
        "video_id": "v111",
    },
}
IMAGE_AD = {
    "id": "222",
    "name": "Image ad",
    "effective_status": "PAUSED",
    "updated_time": "2026-10-01T10:00:00-0300",
    "creative": {
        "id": "c222",
        "object_type": "SHARE",
        "thumbnail_url": "https://scontent.fbcdn.net/t.jpg",
        "image_url": "https://scontent.fbcdn.net/i.jpg",
        "image_hash": "abc123",
    },
}


@pytest.fixture
def mock_ad_account(mocker):
    account = MagicMock()
    mocker.patch("d2b_data.Facebook_Marketing.AdAccount", return_value=account)
    return account


class TestGetAdsCreatives:
    """Tests for Facebook_Marketing.get_ads_creatives."""

    def test_returns_one_row_per_ad(self, fb, mock_ad_account) -> None:
        """Video and image ads map to rows with their creative fields."""
        from d2b_data.Facebook_Marketing import CREATIVE_COLUMNS

        mock_ad_account.get_ads.return_value = [
            _make_ad(VIDEO_AD),
            _make_ad(IMAGE_AD),
        ]
        df = fb.get_ads_creatives()

        assert list(df.columns) == CREATIVE_COLUMNS
        assert len(df) == 2
        video = df.iloc[0]
        assert video["ad_id"] == "111"
        assert video["creative_id"] == "c111"
        assert video["video_id"] == "v111"
        assert pd.isna(video["image_url"])
        assert video["account_id"] == "123456789"
        image = df.iloc[1]
        assert image["image_hash"] == "abc123"
        assert pd.isna(image["video_id"])

    def test_returns_piece_links(self, fb, mock_ad_account) -> None:
        """Link fields from the ad and its creative come through unchanged."""
        ad = {
            **VIDEO_AD,
            "preview_shareable_link": "https://fb.me/abc",
            "creative": {
                **VIDEO_AD["creative"],
                "effective_object_story_id": "120372434674223_1042059044960664",
                "effective_instagram_media_id": "17972515235960182",
                "instagram_permalink_url": "https://www.instagram.com/p/DfhVNIBgNAQ/",
            },
        }
        mock_ad_account.get_ads.return_value = [_make_ad(ad)]
        row = fb.get_ads_creatives().iloc[0]

        assert row["preview_shareable_link"] == "https://fb.me/abc"
        assert row["effective_object_story_id"] == "120372434674223_1042059044960664"
        assert row["effective_instagram_media_id"] == "17972515235960182"
        assert (
            row["instagram_permalink_url"]
            == "https://www.instagram.com/p/DfhVNIBgNAQ/"
        )

    def test_link_fields_are_requested(self, fb, mock_ad_account) -> None:
        """The ad and creative link fields are part of the API request."""
        mock_ad_account.get_ads.return_value = []
        fb.get_ads_creatives()

        fields = mock_ad_account.get_ads.call_args.kwargs["fields"]
        assert "preview_shareable_link" in fields
        creative_field = fields[-1]
        for name in (
            "effective_object_story_id",
            "effective_instagram_media_id",
            "instagram_permalink_url",
        ):
            assert name in creative_field

    def test_legacy_columns_keep_their_order(self) -> None:
        """New link columns are appended; existing columns do not move."""
        from d2b_data.Facebook_Marketing import CREATIVE_COLUMNS

        assert CREATIVE_COLUMNS[:11] == [
            "account_id",
            "ad_id",
            "ad_name",
            "effective_status",
            "updated_time",
            "creative_id",
            "object_type",
            "thumbnail_url",
            "image_url",
            "image_hash",
            "video_id",
        ]

    def test_ad_without_creative_keeps_row(self, fb, mock_ad_account) -> None:
        """An ad with no creative produces a row with empty creative fields."""
        mock_ad_account.get_ads.return_value = [
            _make_ad({"id": "333", "name": "Sin creative"})
        ]
        df = fb.get_ads_creatives()

        assert len(df) == 1
        assert df.iloc[0]["ad_id"] == "333"
        assert pd.isna(df.iloc[0]["creative_id"])

    def test_account_without_ads_returns_empty_with_columns(
        self, fb, mock_ad_account
    ) -> None:
        """No ads yields an empty DataFrame that still has every column."""
        from d2b_data.Facebook_Marketing import CREATIVE_COLUMNS

        mock_ad_account.get_ads.return_value = []
        df = fb.get_ads_creatives()

        assert df.empty
        assert list(df.columns) == CREATIVE_COLUMNS

    def test_list_of_accounts_concatenates(self, fb, mock_ad_account) -> None:
        """Each account is queried and the results are concatenated."""
        mock_ad_account.get_ads.side_effect = [
            [_make_ad(VIDEO_AD)],
            [_make_ad(IMAGE_AD)],
        ]
        df = fb.get_ads_creatives(["1", "2"])

        assert list(df["account_id"]) == ["1", "2"]
        assert mock_ad_account.get_ads.call_count == 2

    def test_empty_account_list_returns_empty(self, fb, mock_ad_account) -> None:
        """An empty account list returns an empty DataFrame without API calls."""
        df = fb.get_ads_creatives([])

        assert df.empty
        mock_ad_account.get_ads.assert_not_called()

    def test_requests_thumbnail_size_and_page_size(self, fb, mock_ad_account) -> None:
        """The creative field carries the thumbnail size and limit is 500."""
        mock_ad_account.get_ads.return_value = []
        fb.get_ads_creatives(thumbnail_size=300)

        kwargs = mock_ad_account.get_ads.call_args.kwargs
        creative_field = kwargs["fields"][-1]
        assert creative_field.startswith(
            "creative.thumbnail_width(300).thumbnail_height(300){"
        )
        assert "thumbnail_url" in creative_field
        assert kwargs["params"] == {"limit": 500}

    def test_effective_status_filter_sent_only_when_given(
        self, fb, mock_ad_account
    ) -> None:
        """effective_status is added to params only when the caller passes it."""
        mock_ad_account.get_ads.return_value = []
        fb.get_ads_creatives(effective_status=["ACTIVE", "ARCHIVED"])

        params = mock_ad_account.get_ads.call_args.kwargs["params"]
        assert params["effective_status"] == ["ACTIVE", "ARCHIVED"]

    @pytest.mark.parametrize("size", [0, -1, "400", 4.5, True, None])
    def test_invalid_thumbnail_size_raises(self, fb, mock_ad_account, size) -> None:
        """Non-positive or non-integer sizes raise ValueError before any call."""
        with pytest.raises(ValueError, match="thumbnail_size"):
            fb.get_ads_creatives(thumbnail_size=size)
        mock_ad_account.get_ads.assert_not_called()

    def test_api_error_propagates(self, fb, mock_ad_account) -> None:
        """Errors from Meta are not swallowed, the caller decides what to do."""
        mock_ad_account.get_ads.side_effect = RuntimeError("meta down")
        with pytest.raises(RuntimeError, match="meta down"):
            fb.get_ads_creatives()


def _meta_error(message, code=1, status=500, subcode=None):
    import json

    from facebook_business.exceptions import FacebookRequestError

    error = {"message": message, "code": code}
    if subcode is not None:
        error["error_subcode"] = subcode
    body = json.dumps({"error": error})
    return FacebookRequestError("Call was not successful", {}, status, {}, body)


TOO_MUCH_DATA = "Please reduce the amount of data you're asking for, then retry"


class _FlakyCursor:
    """Cursor that raises once after yielding the first page, like the SDK."""

    def __init__(self, first_page, second_page, error):
        self.params = {"limit": 500, "after": "page2"}
        self._pages = [list(first_page), error, list(second_page)]
        self._queue = []
        self.limits_requested = []

    def __iter__(self):
        return self

    def __next__(self):
        if not self._queue:
            if not self._pages:
                raise StopIteration()
            page = self._pages.pop(0)
            self.limits_requested.append(self.params["limit"])
            if isinstance(page, Exception):
                raise page
            self._queue = page
        return self._queue.pop(0)


class TestGetAdsCreativesPageShrink:
    """Tests for the adaptive page size of get_ads_creatives."""

    def test_first_page_too_big_retries_with_half_limit(
        self, fb, mock_ad_account
    ) -> None:
        """A size error on the first page retries get_ads with limit halved."""
        mock_ad_account.get_ads.side_effect = [
            _meta_error(TOO_MUCH_DATA),
            [_make_ad(VIDEO_AD)],
        ]
        df = fb.get_ads_creatives()

        assert len(df) == 1
        calls = mock_ad_account.get_ads.call_args_list
        assert [c.kwargs["params"]["limit"] for c in calls] == [500, 250]

    def test_later_page_too_big_keeps_rows_and_resumes(
        self, fb, mock_ad_account
    ) -> None:
        """A size error mid-pagination halves the cursor limit and keeps prior rows."""
        cursor = _FlakyCursor(
            [_make_ad(VIDEO_AD)], [_make_ad(IMAGE_AD)], _meta_error(TOO_MUCH_DATA)
        )
        mock_ad_account.get_ads.return_value = cursor
        df = fb.get_ads_creatives()

        assert list(df["ad_id"]) == ["111", "222"]
        assert cursor.params == {"limit": 250, "after": "page2"}
        assert cursor.limits_requested == [500, 500, 250]

    def test_meta_timeout_subcode_99_retries_with_half_limit(
        self, fb, mock_ad_account
    ) -> None:
        """Code 1 subcode 99 ("unknown error", Meta's timeout) also shrinks the page."""
        mock_ad_account.get_ads.side_effect = [
            _meta_error("An unknown error occurred", 1, 500, subcode=99),
            [_make_ad(VIDEO_AD)],
        ]
        df = fb.get_ads_creatives()

        assert len(df) == 1
        calls = mock_ad_account.get_ads.call_args_list
        assert [c.kwargs["params"]["limit"] for c in calls] == [500, 250]

    def test_code_1_without_subcode_99_is_not_retried(
        self, fb, mock_ad_account
    ) -> None:
        """A generic code 1 with another subcode is not treated as a size error."""
        from facebook_business.exceptions import FacebookRequestError

        mock_ad_account.get_ads.side_effect = _meta_error(
            "An unknown error occurred", 1, 500, subcode=1
        )
        with pytest.raises(FacebookRequestError):
            fb.get_ads_creatives()
        assert mock_ad_account.get_ads.call_count == 1

    def test_other_meta_error_is_not_retried(self, fb, mock_ad_account) -> None:
        """Errors that are not about response size propagate immediately."""
        from facebook_business.exceptions import FacebookRequestError

        mock_ad_account.get_ads.side_effect = _meta_error("Invalid parameter", 100, 400)
        with pytest.raises(FacebookRequestError):
            fb.get_ads_creatives()
        assert mock_ad_account.get_ads.call_count == 1

    def test_gives_up_at_minimum_page_size(self, fb, mock_ad_account) -> None:
        """If even the minimum page is too big, the error propagates."""
        from facebook_business.exceptions import FacebookRequestError

        mock_ad_account.get_ads.side_effect = _meta_error(TOO_MUCH_DATA)
        with pytest.raises(FacebookRequestError):
            fb.get_ads_creatives(page_size=100)
        # 100 -> 50 -> 25 y a 25 ya no se achica más.
        assert mock_ad_account.get_ads.call_count == 3


class TestGetAdsCreativesUpdatedSince:
    """Tests for the incremental updated_since filter of get_ads_creatives."""

    def test_no_filter_by_default(self, fb, mock_ad_account) -> None:
        """Without updated_since no filtering is sent, so every ad comes back."""
        mock_ad_account.get_ads.return_value = []
        fb.get_ads_creatives()

        params = mock_ad_account.get_ads.call_args.kwargs["params"]
        assert "filtering" not in params

    def test_aware_datetime_becomes_unix_filter(self, fb, mock_ad_account) -> None:
        """An aware datetime is sent as a GREATER_THAN unix timestamp."""
        from datetime import datetime, timedelta, timezone

        mock_ad_account.get_ads.return_value = []
        santiago = timezone(timedelta(hours=-3))
        fb.get_ads_creatives(updated_since=datetime(2026, 11, 5, 9, 0, tzinfo=santiago))

        params = mock_ad_account.get_ads.call_args.kwargs["params"]
        assert params["filtering"] == [
            {
                "field": "updated_time",
                "operator": "GREATER_THAN",
                "value": 1793880000,  # 2026-11-05 12:00 UTC
            }
        ]

    def test_naive_datetime_is_treated_as_utc(self, fb, mock_ad_account) -> None:
        """A naive datetime is read as UTC, not as the machine's local time."""
        from datetime import datetime

        mock_ad_account.get_ads.return_value = []
        fb.get_ads_creatives(updated_since=datetime(2026, 11, 5, 12, 0))

        params = mock_ad_account.get_ads.call_args.kwargs["params"]
        assert params["filtering"][0]["value"] == 1793880000

    def test_filter_applies_to_every_account_in_list(
        self, fb, mock_ad_account
    ) -> None:
        """With a list of accounts, each call carries the same filter."""
        from datetime import datetime, timezone

        mock_ad_account.get_ads.return_value = []
        since = datetime(2026, 11, 5, 12, 0, tzinfo=timezone.utc)
        fb.get_ads_creatives(["1", "2"], updated_since=since)

        calls = mock_ad_account.get_ads.call_args_list
        assert len(calls) == 2
        for call in calls:
            assert call.kwargs["params"]["filtering"][0]["value"] == 1793880000

    def test_filter_combines_with_effective_status(self, fb, mock_ad_account) -> None:
        """updated_since and effective_status can be used together."""
        from datetime import datetime, timezone

        mock_ad_account.get_ads.return_value = []
        fb.get_ads_creatives(
            effective_status=["ACTIVE"],
            updated_since=datetime(2026, 11, 5, 12, 0, tzinfo=timezone.utc),
        )

        params = mock_ad_account.get_ads.call_args.kwargs["params"]
        assert params["effective_status"] == ["ACTIVE"]
        assert params["filtering"][0]["field"] == "updated_time"

    @pytest.mark.parametrize("value", ["2026-11-05", 1793880000, "ayer"])
    def test_non_datetime_raises(self, fb, mock_ad_account, value) -> None:
        """Strings or raw timestamps are rejected before calling Meta."""
        with pytest.raises(TypeError, match="updated_since"):
            fb.get_ads_creatives(updated_since=value)


# ---------------------------------------------------------------------------
# get_campaigns
# ---------------------------------------------------------------------------


def _make_campaign(data):
    campaign = MagicMock()
    campaign.export_all_data.return_value = data
    return campaign


ACTIVE_CAMPAIGN = {
    "id": "1001",
    "name": "per-d2b-habitat_traspaso-meta-conversiones",
    "status": "ACTIVE",
    "effective_status": "ACTIVE",
    "objective": "OUTCOME_LEADS",
    "created_time": "2026-10-01T10:00:00-0300",
    "updated_time": "2026-11-01T10:00:00-0300",
    "start_time": "2026-10-01T10:00:00-0300",
    "stop_time": "2026-11-30T23:59:59-0300",
}
PAUSED_CAMPAIGN = {
    "id": "1002",
    "name": "bra-d2b-habitat_apv-meta-alcance",
    "status": "PAUSED",
    "effective_status": "PAUSED",
    "objective": "OUTCOME_AWARENESS",
    "created_time": "2026-10-05T10:00:00-0300",
    "updated_time": "2026-11-02T10:00:00-0300",
    "start_time": "2026-10-05T10:00:00-0300",
}


class TestGetCampaigns:
    """Tests for Facebook_Marketing.get_campaigns."""

    def test_returns_one_row_per_campaign(self, fb, mock_ad_account) -> None:
        """Campaigns map to rows with exact CAMPAIGN_COLUMNS order and raw values."""
        from d2b_data.Facebook_Marketing import CAMPAIGN_COLUMNS, CAMPAIGN_FIELDS

        mock_ad_account.get_campaigns.return_value = [
            _make_campaign(ACTIVE_CAMPAIGN),
            _make_campaign(PAUSED_CAMPAIGN),
        ]
        df = fb.get_campaigns()

        assert list(df.columns) == CAMPAIGN_COLUMNS
        assert len(df) == 2

        kwargs = mock_ad_account.get_campaigns.call_args.kwargs
        assert kwargs["fields"] == CAMPAIGN_FIELDS
        assert kwargs["params"] == {"limit": 500}

        first = df.iloc[0]
        assert first["account_id"] == "123456789"
        assert first["campaign_id"] == "1001"
        assert first["campaign_name"] == "per-d2b-habitat_traspaso-meta-conversiones"
        assert first["status"] == "ACTIVE"
        assert first["effective_status"] == "ACTIVE"
        assert first["objective"] == "OUTCOME_LEADS"
        assert first["stop_time"] == "2026-11-30T23:59:59-0300"

    def test_missing_optional_fields_produce_nan(self, fb, mock_ad_account) -> None:
        """Campaigns without stop_time or other optional fields keep the row."""
        mock_ad_account.get_campaigns.return_value = [_make_campaign(PAUSED_CAMPAIGN)]
        df = fb.get_campaigns()

        assert len(df) == 1
        assert df.iloc[0]["campaign_id"] == "1002"
        assert df.iloc[0]["status"] == "PAUSED"
        assert pd.isna(df.iloc[0]["stop_time"])

    def test_account_without_campaigns_returns_empty_with_columns(
        self, fb, mock_ad_account
    ) -> None:
        """No campaigns yields an empty DataFrame that still has CAMPAIGN_COLUMNS."""
        from d2b_data.Facebook_Marketing import CAMPAIGN_COLUMNS

        mock_ad_account.get_campaigns.return_value = []
        df = fb.get_campaigns()

        assert df.empty
        assert list(df.columns) == CAMPAIGN_COLUMNS

    def test_list_of_accounts_concatenates(self, fb, mock_ad_account) -> None:
        """Each account is queried and the results are concatenated."""
        mock_ad_account.get_campaigns.side_effect = [
            [_make_campaign(ACTIVE_CAMPAIGN)],
            [_make_campaign(PAUSED_CAMPAIGN)],
        ]
        df = fb.get_campaigns(["1", "2"])

        assert list(df["account_id"]) == ["1", "2"]
        assert list(df["campaign_id"]) == ["1001", "1002"]
        assert mock_ad_account.get_campaigns.call_count == 2

    def test_empty_account_list_returns_empty(self, fb, mock_ad_account) -> None:
        """An empty account list returns an empty DataFrame without API calls."""
        from d2b_data.Facebook_Marketing import CAMPAIGN_COLUMNS

        df = fb.get_campaigns([])

        assert df.empty
        assert list(df.columns) == CAMPAIGN_COLUMNS
        mock_ad_account.get_campaigns.assert_not_called()

    def test_effective_status_filter_sent_only_when_given(
        self, fb, mock_ad_account
    ) -> None:
        """effective_status is added to params only when the caller passes it."""
        mock_ad_account.get_campaigns.return_value = []
        fb.get_campaigns(effective_status=["ACTIVE", "PAUSED"])

        params = mock_ad_account.get_campaigns.call_args.kwargs["params"]
        assert params["effective_status"] == ["ACTIVE", "PAUSED"]

    @pytest.mark.parametrize("size", [0, -1, "500", 4.5, True, None])
    def test_invalid_page_size_raises(self, fb, mock_ad_account, size) -> None:
        """Non-positive or non-integer page_size raises ValueError before any call."""
        with pytest.raises(ValueError, match="page_size"):
            fb.get_campaigns(page_size=size)
        mock_ad_account.get_campaigns.assert_not_called()

    def test_api_error_propagates(self, fb, mock_ad_account) -> None:
        """Non-retryable errors from Meta propagate immediately."""
        mock_ad_account.get_campaigns.side_effect = RuntimeError("meta down")
        with pytest.raises(RuntimeError, match="meta down"):
            fb.get_campaigns()


class TestGetCampaignsPageShrink:
    """Tests for the adaptive page size of get_campaigns."""

    def test_first_page_too_big_retries_with_half_limit(
        self, fb, mock_ad_account
    ) -> None:
        """A size error on the first page retries get_campaigns with limit halved."""
        mock_ad_account.get_campaigns.side_effect = [
            _meta_error(TOO_MUCH_DATA),
            [_make_campaign(ACTIVE_CAMPAIGN)],
        ]
        df = fb.get_campaigns()

        assert len(df) == 1
        calls = mock_ad_account.get_campaigns.call_args_list
        assert [c.kwargs["params"]["limit"] for c in calls] == [500, 250]

    def test_later_page_too_big_keeps_rows_and_resumes(
        self, fb, mock_ad_account
    ) -> None:
        """A size error mid-pagination halves the cursor limit and keeps prior rows."""
        cursor = _FlakyCursor(
            [_make_campaign(ACTIVE_CAMPAIGN)],
            [_make_campaign(PAUSED_CAMPAIGN)],
            _meta_error(TOO_MUCH_DATA),
        )
        mock_ad_account.get_campaigns.return_value = cursor
        df = fb.get_campaigns()

        assert list(df["campaign_id"]) == ["1001", "1002"]
        assert cursor.params == {"limit": 250, "after": "page2"}
        assert cursor.limits_requested == [500, 500, 250]

    def test_meta_timeout_subcode_99_retries_with_half_limit(
        self, fb, mock_ad_account
    ) -> None:
        """Code 1 subcode 99 ("unknown error", Meta's timeout) also shrinks the page."""
        mock_ad_account.get_campaigns.side_effect = [
            _meta_error("An unknown error occurred", 1, 500, subcode=99),
            [_make_campaign(ACTIVE_CAMPAIGN)],
        ]
        df = fb.get_campaigns()

        assert len(df) == 1
        calls = mock_ad_account.get_campaigns.call_args_list
        assert [c.kwargs["params"]["limit"] for c in calls] == [500, 250]

    def test_other_meta_error_is_not_retried(self, fb, mock_ad_account) -> None:
        """Errors that are not about response size propagate immediately."""
        from facebook_business.exceptions import FacebookRequestError

        mock_ad_account.get_campaigns.side_effect = _meta_error(
            "Invalid parameter", 100, 400
        )
        with pytest.raises(FacebookRequestError):
            fb.get_campaigns()
        assert mock_ad_account.get_campaigns.call_count == 1


class TestGetCampaignsUpdatedSince:
    """Tests for the incremental updated_since filter of get_campaigns."""

    def test_no_filter_by_default(self, fb, mock_ad_account) -> None:
        """Without updated_since no filtering is sent."""
        mock_ad_account.get_campaigns.return_value = []
        fb.get_campaigns()

        params = mock_ad_account.get_campaigns.call_args.kwargs["params"]
        assert "filtering" not in params

    def test_aware_datetime_becomes_unix_filter(self, fb, mock_ad_account) -> None:
        """An aware datetime is sent as a GREATER_THAN unix timestamp."""
        from datetime import datetime, timedelta, timezone

        mock_ad_account.get_campaigns.return_value = []
        santiago = timezone(timedelta(hours=-3))
        fb.get_campaigns(updated_since=datetime(2026, 11, 5, 9, 0, tzinfo=santiago))

        params = mock_ad_account.get_campaigns.call_args.kwargs["params"]
        assert params["filtering"] == [
            {
                "field": "updated_time",
                "operator": "GREATER_THAN",
                "value": 1793880000,
            }
        ]

    def test_naive_datetime_is_treated_as_utc(self, fb, mock_ad_account) -> None:
        """A naive datetime is read as UTC."""
        from datetime import datetime

        mock_ad_account.get_campaigns.return_value = []
        fb.get_campaigns(updated_since=datetime(2026, 11, 5, 12, 0))

        params = mock_ad_account.get_campaigns.call_args.kwargs["params"]
        assert params["filtering"][0]["value"] == 1793880000

    def test_filter_combines_with_effective_status(self, fb, mock_ad_account) -> None:
        """updated_since and effective_status can be used together."""
        from datetime import datetime, timezone

        mock_ad_account.get_campaigns.return_value = []
        fb.get_campaigns(
            effective_status=["ACTIVE"],
            updated_since=datetime(2026, 11, 5, 12, 0, tzinfo=timezone.utc),
        )

        params = mock_ad_account.get_campaigns.call_args.kwargs["params"]
        assert params["effective_status"] == ["ACTIVE"]
        assert params["filtering"][0]["field"] == "updated_time"

    @pytest.mark.parametrize("value", ["2026-11-05", 1793880000, "ayer"])
    def test_non_datetime_raises(self, fb, mock_ad_account, value) -> None:
        """Strings or raw timestamps are rejected before calling Meta."""
        with pytest.raises(TypeError, match="updated_since"):
            fb.get_campaigns(updated_since=value)
        mock_ad_account.get_ads.assert_not_called()
