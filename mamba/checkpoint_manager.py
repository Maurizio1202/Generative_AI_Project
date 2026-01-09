import torch
import os
import time

SEQUENCE_DIGITS=6
CHECKPOINT_EXTENSION=os.path.normcase('.ckp')
TEMP_EXTENSION='.tmp'

class CheckpointManager:
    def __init__(self, folder=os.curdir, prefix='', kept_checkpoints=10):
        self.folder=self.normalize_folder(folder)
        self.prefix=os.path.normcase(prefix)
        self.kept_checkpoints=int(kept_checkpoints)
        assert self.kept_checkpoints>0 
        self.last_save_time=0.0

    def load_last_checkpoint(self, **kwargs):
        lst=self.list_checkpoint_files()
        if not lst:
            return None
        self.sort_checkpoint_list(lst)
        fname=lst[-1][1]
        return torch.load(fname, **kwargs)

    def save_checkpoint(self, data):
        lst=self.list_checkpoint_files()
        self.sort_checkpoint_list(lst)
        if not lst:
            index=1
        else:
            index=(lst[-1][0]+1)%(10**SEQUENCE_DIGITS)
        base_name=self.get_base_name(index)
        temp_name=base_name+TEMP_EXTENSION
        torch.save(data, temp_name)
        checkpoint_name=base_name+CHECKPOINT_EXTENSION
        os.rename(temp_name, checkpoint_name)
        to_be_deleted=len(lst)-self.kept_checkpoints+1
        for i in range(to_be_deleted):
            fname=lst[i][1]
            os.remove(fname)
        self.last_save_time=time.time()

    def get_last_save_time(self):
        return self.last_save_time

    def normalize_folder(self, folder):
        folder=os.path.abspath(folder)
        if not os.path.exists(folder):
            os.makedirs(folder, mode=0o700)
        return folder

    def list_checkpoint_files(self):
        lst=[]
        for name in os.listdir(self.folder):
            valid, seq=self.parse_name(name)
            if valid:
                name=os.path.join(self.folder, name)
                lst.append((seq, name))
        return lst

    def parse_name(self, name):
        name=os.path.normcase(name)
        base, ext=os.path.splitext(name)
        if ext!=CHECKPOINT_EXTENSION or not base.startswith(self.prefix):
            return False, 0
        seqpart=base[len(self.prefix):]
        if len(seqpart)!=SEQUENCE_DIGITS or not seqpart.isdigit():
            return False, 0
        return True, int(seqpart)

    def sort_checkpoint_list(self, cp_list):
        n=len(cp_list)
        all_9=10**SEQUENCE_DIGITS-1
        if n<=1: return
        cp_list.sort()
        seq_max=cp_list[-1][0]
        if seq_max!=all_9: return
        offset=all_9+1
        i=0
        while cp_list[i][0]==i:
            cp_list[i] = (cp_list[i][0]+offset, cp_list[i][1])
            i += 1
        cp_list.sort()
        i=-1
        while cp_list[i][0]>=offset:
            cp_list[i] = (cp_list[i][0]-offset, cp_list[i][1])
            i -= 1

    def get_base_name(self, index):
        name=self.prefix+format(index, f"0{SEQUENCE_DIGITS}d")
        return os.path.join(self.folder, name)