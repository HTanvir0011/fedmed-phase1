"""Tiny builder for Word's native equation markup (OMML), enough for the manuscript's display equations. Every function
returns an XML string; italic is the default for math runs (variables), upright with up=True."""
from xml.sax.saxutils import escape

M = 'http://schemas.openxmlformats.org/officeDocument/2006/math'
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
_FONT = '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr>'


def r(text, up=False):
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if up else ''
    return f'<m:r>{sty}{_FONT}<m:t xml:space="preserve">{escape(text)}</m:t></m:r>'


def t(text):  # upright text inside math (words, operators, numbers)
    return r(text, up=True)


def sub(base, s):
    return f'<m:sSub><m:e>{base}</m:e><m:sub>{s}</m:sub></m:sSub>'


def sup(base, s):
    return f'<m:sSup><m:e>{base}</m:e><m:sup>{s}</m:sup></m:sSup>'


def subsup(base, s, p):
    return f'<m:sSubSup><m:e>{base}</m:e><m:sub>{s}</m:sub><m:sup>{p}</m:sup></m:sSubSup>'


def frac(num, den):
    return f'<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>'


def nary(chr_, lo, hi, body):
    hide = '' if hi else '<m:supHide m:val="1"/>'
    return (f'<m:nary><m:naryPr><m:chr m:val="{chr_}"/><m:limLoc m:val="undOvr"/>{hide}</m:naryPr>'
            f'<m:sub>{lo}</m:sub><m:sup>{hi}</m:sup><m:e>{body}</m:e></m:nary>')


def bar(x):
    return f'<m:bar><m:barPr><m:pos m:val="top"/></m:barPr><m:e>{x}</m:e></m:bar>'


def hat(x):
    return f'<m:acc><m:accPr><m:chr m:val="&#770;"/></m:accPr><m:e>{x}</m:e></m:acc>'


def par(x):
    return f'<m:d><m:e>{x}</m:e></m:d>'


def omath(*parts):
    return f'<m:oMath xmlns:m="{M}" xmlns:w="{W}">{"".join(parts)}</m:oMath>'
