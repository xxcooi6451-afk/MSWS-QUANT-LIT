from deploy.news_negative import NEGATIVE_KEYWORDS, POSITIVE_KEYWORDS, score_titles


def test_score_titles_keyword_hit():
    titles = ["关于收到警示函的公告", "2024年年度报告", "股东减持股份计划公告"]
    score, hits = score_titles(titles)
    assert score == 2
    assert len(hits) == 2


def test_score_titles_clean():
    score, hits = score_titles(["年度利润分配方案", "召开股东大会通知"])
    assert score == 0
    assert hits == []


def test_keywords_cover_core_categories():
    for kw in ("处罚", "警示", "问询", "违规", "减持", "退市", "诉讼", "立案"):
        assert kw in NEGATIVE_KEYWORDS


def test_score_titles_positive_hit():
    titles = ["关于股东增持公司股份的公告", "重大项目中标公告", "风险提示公告"]
    score, hits = score_titles(titles, POSITIVE_KEYWORDS)
    assert score == 2


def test_positive_keywords_cover_core():
    for kw in ("增持", "回购", "中标", "预增", "分红", "扭亏"):
        assert kw in POSITIVE_KEYWORDS
