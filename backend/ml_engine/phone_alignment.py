"""Apply dictionary-constrained English phone timing to offline caption segments."""
import pyphen
from pocketsphinx import Decoder

VOWELS = set("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())


class PhoneAligner:
    def __init__(self, pronunciations=None):
        self.decoder = Decoder(lm=None, cmn="batch", loglevel="ERROR")
        self.spelling = pyphen.Pyphen(lang="en_US")
        for word, phones in (pronunciations or {}).items():
            if not self.decoder.lookup_word(word):
                self.decoder.add_word(word, phones)

    def align(self, transcript, pcm, start_ms):
        self.decoder.set_align_text(" ".join(transcript))
        for subwords in (False, True):
            if subwords:
                self.decoder.set_alignment()
            self.decoder.start_utt()
            self.decoder.process_raw(pcm, full_utt=True)
            self.decoder.end_utt()
        return [(w.name, start_ms + w.start * 10, start_ms + (w.start+w.duration)*10,
                 [(p.name, start_ms+p.start*10) for p in w])
                for w in self.decoder.get_alignment() if not w.name.startswith(("<","["))]

    def offsets(self, text, phones, onset):
        spelling = text.strip(".,?!").lower()
        groups = self.spelling.inserted(spelling).split("-")
        nuclei = [i for i,(phone,_) in enumerate(phones) if phone in VOWELS]
        if len(nuclei) != len(groups) or len(groups)==1:
            return [0]*len(text)
        # Assign one intervocalic consonant to the following syllable unless
        # its spelling starts with a vowel, e.g. the suffix -ing in captioning.
        offsets = []
        for i,group in enumerate(groups):
            index = nuclei[i]
            if i and group[0] not in "aeiou" and index-1 > nuclei[i-1]:
                index -= 1
            time = max(0, phones[index][1]-onset) if i else 0
            offsets.extend([time]*len(group))
        return offsets + [offsets[-1]]*(len(text)-len(offsets))
