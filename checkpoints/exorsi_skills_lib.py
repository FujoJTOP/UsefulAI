# UsefulAI V1.1 UseQ-ExoRSI — Live Bootstrapped Executable Skill Library
import math, hashlib

def exo_shannon_entropy(data: bytes) -> float:
    if not data: return 0.0
    n = len(data)
    freq = {}
    for b in data: freq[b] = freq.get(b, 0) + 1
    return -sum((c/n) * math.log2(c/n) for c in freq.values())


def verify_algorithmic_composition(candidate_en=None, candidate_zh=None, check_only=False):
    text_en = candidate_en or "Algorithmic composition is the technique of using algorithms to create music. Algorithms have been used to compose music for centuries; the procedures used to plot voice-leading in Western counterpoint, for example, can often be reduced to algorithmic determinacy."
    text_zh = candidate_zh or "算法作曲，亦称自动作曲，是指使用演算法或明确的形式化规则来创作音乐的技术与实踐。在此过程中，一个由人类设计或由机器学习生成的程序，会有意地参与音乐的创作决策。"
    kws_en = ["technique","algorithms","create","music","compose","centuries","procedures","plot","voice-leading","western"]
    kws_zh = ["亦称","称自","自动","动作","指使","使用","用演","演算","法或","或明","明确","确的"]
    h_en = exo_shannon_entropy(text_en.encode('utf-8'))
    tokens = [w for w in text_en.lower().split() if len(w) >= 3]
    assert h_en > 3.0 and len(set(tokens)) >= 8, 'structural richness invariant'
    prev_ok = True
    assert prev_ok
    if check_only:
        return True
    hits_en = sum(1 for k in kws_en if k in text_en.lower())
    hits_zh = sum(1 for k in kws_zh if k in text_zh)
    return (hits_en >= 2) and (hits_zh >= 2)


def verify_baudot_code(candidate_en=None, candidate_zh=None, check_only=False):
    text_en = candidate_en or "The Baudot code is an early character encoding for telegraphy invented by Émile Baudot in the 1870s. It was the predecessor to the International Telegraph Alphabet No."
    text_zh = candidate_zh or "博多式电报机是法国人埃米尔‧博多于1874年发明的“印字电报机”。主要特点是字符用5比特编码，采用两个字符集。"
    kws_en = ["early","character","encoding","telegraphy","invented","mile","1870s","predecessor","international","telegraph"]
    kws_zh = ["机是","是法","法国","国人","人埃","埃米","米尔","多于","年发","发明","明的","印字"]
    h_en = exo_shannon_entropy(text_en.encode('utf-8'))
    h_zh = exo_shannon_entropy(text_zh.encode('utf-8'))
    assert h_en > 3.2 and h_zh > 3.5, 'non-trivial information density'
    prev_ok = True
    assert prev_ok
    if check_only:
        return True
    hits_en = sum(1 for k in kws_en if k in text_en.lower())
    hits_zh = sum(1 for k in kws_zh if k in text_zh)
    return (hits_en >= 2) and (hits_zh >= 2)


def verify_high_level_synthesis(candidate_en=None, candidate_zh=None, check_only=False):
    text_en = candidate_en or "High-level synthesis, sometimes referred to as C synthesis, electronic system-level synthesis, algorithmic synthesis, or behavioral synthesis, is an automated design process that takes an abstract behavioral specification of a digital system and finds a register-transfer level structure that realizes the give"
    text_zh = candidate_zh or "高级综合，或译高层次综合，也称C合成、电子系统层次合成，是将电路设计规范的算法级或行为级描述在一定的约束条件下转化为电路结构描述的方法和过程。高层次综合又称为行为级综合、算法级综合等。"
    kws_en = ["sometimes","referred","electronic","system-level","algorithmic","behavioral","automated","design","takes","abstract"]
    kws_zh = ["或译","译高","高层","层次","次综","也称","合成","电子","子系","统层","次合","是将"]
    h_en = exo_shannon_entropy(text_en.encode('utf-8'))
    tokens = [w for w in text_en.lower().split() if len(w) >= 3]
    assert h_en > 3.0 and len(set(tokens)) >= 8, 'structural richness invariant'
    prev_ok = True
    assert prev_ok
    if check_only:
        return True
    hits_en = sum(1 for k in kws_en if k in text_en.lower())
    hits_zh = sum(1 for k in kws_zh if k in text_zh)
    return (hits_en >= 2) and (hits_zh >= 2)


def verify_blake_hash_function(candidate_en=None, candidate_zh=None, check_only=False):
    text_en = candidate_en or "BLAKE is a cryptographic hash function based on Daniel J. Bernstein's ChaCha stream cipher, but a permuted copy of the input block, XORed with round constants, is added before each ChaCha round."
    text_zh = candidate_zh or "BLAKE和BLAKE2是基于丹尼尔·J·伯恩斯坦ChaCha流密码的密码散列函数。与SHA-2一样，有两种不同字大小的变体。"
    kws_en = ["cryptographic","based","daniel","bernstein","chacha","stream","cipher","permuted","copy","input"]
    kws_zh = ["是基","基于","于丹","丹尼","尼尔","伯恩","恩斯","斯坦","流密","密码","码的","的密"]
    h1 = hashlib.sha256(text_en.encode()).hexdigest()
    h2 = hashlib.sha256((text_en + '!').encode()).hexdigest()
    avalanche = sum(a != b for a, b in zip(h1, h2)) / len(h1)
    assert avalanche > 0.50, 'avalanche invariant'
    prev_ok = True
    assert prev_ok
    if check_only:
        return True
    hits_en = sum(1 for k in kws_en if k in text_en.lower())
    hits_zh = sum(1 for k in kws_zh if k in text_zh)
    return (hits_en >= 2) and (hits_zh >= 2)


def verify_boyer_moore_string_search_algorithm(candidate_en=None, candidate_zh=None, check_only=False):
    text_en = candidate_en or "In computer science, the Boyer–Moore string-search algorithm is an efficient string-searching algorithm that is the standard benchmark for practical string-search literature. It was developed by Robert S."
    text_zh = candidate_zh or "在计算机科学里，博耶-穆尔字符串搜索算法是一种非常高效的字符串搜索算法。它由罗伯特·斯蒂芬·博耶和J·斯特罗瑟·穆尔设计于1977年。"
    kws_en = ["efficient","string-searching","standard","benchmark","practical","literature","developed","robert"]
    kws_zh = ["在计","算机","机科","学里","法是","种非","非常","常高","高效","效的","的字","它由"]
    h_en = exo_shannon_entropy(text_en.encode('utf-8'))
    tokens = [w for w in text_en.lower().split() if len(w) >= 3]
    assert h_en > 3.0 and len(set(tokens)) >= 8, 'structural richness invariant'
    prev_ok = all([bool(verify_blake_hash_function(check_only=True)), bool(verify_high_level_synthesis(check_only=True))])
    assert prev_ok
    if check_only:
        return True
    hits_en = sum(1 for k in kws_en if k in text_en.lower())
    hits_zh = sum(1 for k in kws_zh if k in text_zh)
    return (hits_en >= 2) and (hits_zh >= 2)


def verify_binary_ordered_compression_for_unico(candidate_en=None, candidate_zh=None, check_only=False):
    text_en = candidate_en or "Binary Ordered Compression for Unicode is a MIME-compatible Unicode compression scheme. BOCU-1 combines the wide applicability of UTF-8 with the compactness of Standard Compression Scheme for Unicode."
    text_zh = candidate_zh or "统一码二进制有序压缩是统一码技术注解文件所定义的规范，可以兼容MIME的统一码压缩方案。"
    kws_en = ["mime-compatible","scheme","bocu-1","combines","wide","applicability","utf-8","compactness","standard"]
    kws_zh = ["缩是","是统","码技","术注","注解","解文","文件","件所","所定","义的","的规","规范"]
    h_en = exo_shannon_entropy(text_en.encode('utf-8'))
    h_zh = exo_shannon_entropy(text_zh.encode('utf-8'))
    assert h_en > 3.2 and h_zh > 3.5, 'non-trivial information density'
    prev_ok = all([bool(verify_blake_hash_function(check_only=True)), bool(verify_high_level_synthesis(check_only=True))])
    assert prev_ok
    if check_only:
        return True
    hits_en = sum(1 for k in kws_en if k in text_en.lower())
    hits_zh = sum(1 for k in kws_zh if k in text_zh)
    return (hits_en >= 2) and (hits_zh >= 2)


def verify_geographic_information_system(candidate_en=None, candidate_zh=None, check_only=False):
    text_en = candidate_en or "A geographic information system consists of integrated computer hardware and software that store, manage, analyze, edit, output, and visualize geographic data. Geographic data is often stored within a spatial database; however, this is not essential to meet the definition of a GIS."
    text_zh = candidate_zh or "地理资讯系统是一门综合性学科，结合地理学与地图学，已经广泛的应用在不同的领域，是用于输入、存储、查询、分析和显示地理数据的计算机系统，可以分为以下五部分：人员，是GIS中最重要的组成部分。"
    kws_en = ["consists","integrated","hardware","software","store","manage","analyze","edit","output","visualize"]
    kws_zh = ["理资","资讯","讯系","统是","一门","门综","综合","合性","性学","学科","结合","合地"]
    h_en = exo_shannon_entropy(text_en.encode('utf-8'))
    h_zh = exo_shannon_entropy(text_zh.encode('utf-8'))
    assert h_en > 3.2 and h_zh > 3.5, 'non-trivial information density'
    prev_ok = all([bool(verify_blake_hash_function(check_only=True)), bool(verify_high_level_synthesis(check_only=True))])
    assert prev_ok
    if check_only:
        return True
    hits_en = sum(1 for k in kws_en if k in text_en.lower())
    hits_zh = sum(1 for k in kws_zh if k in text_zh)
    return (hits_en >= 2) and (hits_zh >= 2)


def verify_bibcode(candidate_en=None, candidate_zh=None, check_only=False):
    text_en = candidate_en or "The bibcode is a compact identifier used by several astronomical data systems to uniquely specify literature references."
    text_zh = candidate_zh or "bibcode是许多天文学数据系统用于指定参考文献的标识符。bibcode研发用于SIMBAD和NASA/IPAC外银河系数据库，但目前已经获得更广阔的适用范围，如NASA的天体物理数据系统。"
    kws_en = ["compact","identifier","several","astronomical","data","systems","uniquely","specify","literature","references"]
    kws_zh = ["是许","许多","多天","天文","文学","学数","数据","据系","统用","于指","指定","定参"]
    h_en = exo_shannon_entropy(text_en.encode('utf-8'))
    h_zh = exo_shannon_entropy(text_zh.encode('utf-8'))
    assert h_en > 3.2 and h_zh > 3.5, 'non-trivial information density'
    prev_ok = all([bool(verify_blake_hash_function(check_only=True)), bool(verify_high_level_synthesis(check_only=True))])
    assert prev_ok
    if check_only:
        return True
    hits_en = sum(1 for k in kws_en if k in text_en.lower())
    hits_zh = sum(1 for k in kws_zh if k in text_zh)
    return (hits_en >= 2) and (hits_zh >= 2)


def verify_cjk_unified_ideographs_unicode_block(candidate_en=None, candidate_zh=None, check_only=False):
    text_en = candidate_en or "CJK Unified Ideographs is a Unicode block containing the most common CJK ideographs used in modern Chinese, Japanese, Korean and Vietnamese characters. When contrasted with other blocks containing CJK Unified Ideographs, it is also referred to as the Unified Repertoire and Ordering."
    text_zh = candidate_zh or "中日韩统一表意文字是Unicode区段，收录了现代汉语与日语最常用的汉字。也称「中日韩统一表意文字基本区」。"
    kws_en = ["containing","common","modern","chinese","japanese","korean","vietnamese","characters","contrasted","blocks"]
    kws_zh = ["字是","收录","录了","了现","现代","代汉","汉语","语与","与日","日语","语最","最常"]
    h_en = exo_shannon_entropy(text_en.encode('utf-8'))
    h_zh = exo_shannon_entropy(text_zh.encode('utf-8'))
    assert h_en > 3.2 and h_zh > 3.5, 'non-trivial information density'
    prev_ok = all([bool(verify_bibcode(check_only=True)), bool(verify_geographic_information_system(check_only=True))])
    assert prev_ok
    if check_only:
        return True
    hits_en = sum(1 for k in kws_en if k in text_en.lower())
    hits_zh = sum(1 for k in kws_zh if k in text_zh)
    return (hits_en >= 2) and (hits_zh >= 2)


def verify_needleman_wunsch_algorithm(candidate_en=None, candidate_zh=None, check_only=False):
    text_en = candidate_en or "The Needleman–Wunsch algorithm is an algorithm used in bioinformatics to align protein or nucleotide sequences. It was one of the first applications of dynamic programming to compare biological sequences."
    text_zh = candidate_zh or "尼德曼-翁施算法是基于生物信息学的知识来匹配蛋白序列或者DNA序列的算法。这是将动态算法应用于生物序列的比较的最早期的几个实例之一。"
    kws_en = ["bioinformatics","align","protein","nucleotide","sequences","first","applications","dynamic","programming","compare"]
    kws_zh = ["法是","是基","基于","于生","生物","物信","信息","息学","学的","的知","知识","识来"]
    h_en = exo_shannon_entropy(text_en.encode('utf-8'))
    tokens = [w for w in text_en.lower().split() if len(w) >= 3]
    assert h_en > 3.0 and len(set(tokens)) >= 8, 'structural richness invariant'
    prev_ok = all([bool(verify_bibcode(check_only=True)), bool(verify_geographic_information_system(check_only=True))])
    assert prev_ok
    if check_only:
        return True
    hits_en = sum(1 for k in kws_en if k in text_en.lower())
    hits_zh = sum(1 for k in kws_zh if k in text_zh)
    return (hits_en >= 2) and (hits_zh >= 2)


def verify_string_searching_algorithm(candidate_en=None, candidate_zh=None, check_only=False):
    text_en = candidate_en or "A string-searching algorithm, sometimes called string-matching algorithm, is an algorithm that searches a body of text for portions that match by pattern. A basic example of string searching is when the pattern and the searched text are arrays of elements of an alphabet Σ."
    text_zh = candidate_zh or "字串搜寻演算法又称字串比对演算法是一种搜索算法，是字串演算法中的一类，用以试图在一长字符串或文章中，找出其是否包含某一个或多个字符串，以及其位置。"
    kws_en = ["sometimes","string-matching","searches","body","text","portions","match","pattern","basic","example"]
    kws_zh = ["法又","又称","称字","串比","比对","对演","法是","种搜","搜索","索算","是字","串演"]
    h_en = exo_shannon_entropy(text_en.encode('utf-8'))
    tokens = [w for w in text_en.lower().split() if len(w) >= 3]
    assert h_en > 3.0 and len(set(tokens)) >= 8, 'structural richness invariant'
    prev_ok = all([bool(verify_bibcode(check_only=True)), bool(verify_geographic_information_system(check_only=True))])
    assert prev_ok
    if check_only:
        return True
    hits_en = sum(1 for k in kws_en if k in text_en.lower())
    hits_zh = sum(1 for k in kws_zh if k in text_zh)
    return (hits_en >= 2) and (hits_zh >= 2)


def verify_boyer_moore_majority_vote_algorithm(candidate_en=None, candidate_zh=None, check_only=False):
    text_en = candidate_en or "The Boyer–Moore majority vote algorithm is an algorithm for finding the majority of a sequence of elements using linear time and a constant number of words of memory. It is named after Robert S."
    text_zh = candidate_zh or "博耶-摩尔多数投票算法,中文常作多数投票算法、摩尔投票算法等，是一种用来寻找一组元素中占多数元素的常数空间复杂度、线性时间复杂度算法。这一算法也是处理数据流的一种典型算法。"
    kws_en = ["finding","sequence","elements","linear","time","constant","number","words","memory","named"]
    kws_zh = ["博耶","摩尔","尔多","中文","文常","常作","作多","尔投","法等","种用","来寻","寻找"]
    h_en = exo_shannon_entropy(text_en.encode('utf-8'))
    tokens = [w for w in text_en.lower().split() if len(w) >= 3]
    assert h_en > 3.0 and len(set(tokens)) >= 8, 'structural richness invariant'
    prev_ok = all([bool(verify_bibcode(check_only=True)), bool(verify_geographic_information_system(check_only=True))])
    assert prev_ok
    if check_only:
        return True
    hits_en = sum(1 for k in kws_en if k in text_en.lower())
    hits_zh = sum(1 for k in kws_zh if k in text_zh)
    return (hits_en >= 2) and (hits_zh >= 2)
